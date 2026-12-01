"""Offline tests for wlan.MonitorStation, with a fake monitor and a fake TAP.

Run with: python -m pytest tests
"""

import pytest
import trio

from ldn import wlan

BSSID = wlan.MACAddress("98:b6:e9:03:44:77")
ME = wlan.MACAddress("02:00:00:00:00:01")
KEY = bytes(range(16))
SSID_HEX = "00112233445566778899aabbccddeeff"
CHANNEL = 11


class FakeMonitor:
    """Stands in for wlan.Monitor: records what is sent, replays what is fed."""

    def __init__(self):
        self.sent = []
        self._send, self._recv = trio.open_memory_channel(100)

    def address(self):
        return ME

    async def send_frame(self, frame):
        frame.encode()  # must be encodable
        self.sent.append(frame)

    async def recv_frame(self, *, mgmt_subtype_filter=None):
        return await self._recv.receive()

    def feed(self, frame):
        self._send.send_nowait(frame)


class FakeTap:
    def __init__(self):
        self.written = []
        self.addresses = []
        self.neighbors = []
        self.ipv6_disabled = False
        self._send, self._recv = trio.open_memory_channel(100)

    def disable_ipv6(self):
        self.ipv6_disabled = True

    async def write(self, data):
        self.written.append(data)

    async def read(self):
        return await self._recv.receive()

    def feed(self, data):
        self._send.send_nowait(data)

    async def add_address(self, local, broadcast, prefix=24):
        self.addresses.append((local, broadcast, prefix))

    async def add_neighbor(self, ip, mac):
        self.neighbors.append(("add", ip, mac))

    async def remove_neighbor(self, ip, mac):
        self.neighbors.append(("remove", ip, mac))


def make_station(key=KEY):
    monitor, tap = FakeMonitor(), FakeTap()
    sta = wlan.MonitorStation(monitor, tap, BSSID, SSID_HEX, CHANNEL, key)
    return sta, monitor, tap


def auth_response(status=0):
    frame = wlan.AuthenticationFrame()
    frame.source = BSSID
    frame.target = ME
    frame.bssid = BSSID
    frame.algorithm = wlan.WLAN_AUTH_OPEN
    frame.sequence = 2
    frame.status_code = status
    return frame


def assoc_response(status=0):
    frame = wlan.AssociationResponse()
    frame.source = BSSID
    frame.target = ME
    frame.status_code = status
    frame.aid = 1
    return frame


def over_the_air(frame):
    """Encode and decode a frame like the monitor socket would."""
    decoded = type(frame)()
    decoded.decode(frame.encode())
    return decoded


def host_data(payload, protocol, key=KEY, target=ME, nonce=1):
    """A data frame as the host (access point) sends it to us."""
    snap = wlan.SNAPHeader()
    snap.protocol = protocol
    snap.payload = payload
    frame = wlan.DataFrame()
    frame.target = target
    frame.source = BSSID
    frame.bssid = BSSID
    frame.fromds = True
    frame.payload = snap.encode()
    if key is not None:
        frame.encrypt(key, nonce, 1 if target.is_broadcast() else 0)
    return over_the_air(frame)


async def connected(sta, monitor):
    """Runs the handshake against a host that answers right away."""
    monitor.feed(auth_response())
    monitor.feed(assoc_response())


def run(coro):
    """Runs a coroutine to completion (accepts the coroutine object)."""
    async def runner():
        return await coro

    trio.run(runner)


def test_handshake_sends_auth_and_association():
    sta, monitor, tap = make_station()

    async def main():
        await connected(sta, monitor)
        async with sta.connect():
            pass

    run(main())
    auth, assoc = monitor.sent[0], monitor.sent[1]
    assert isinstance(auth, wlan.AuthenticationFrame)
    assert (auth.source, auth.target, auth.bssid) == (ME, BSSID, BSSID)
    assert (auth.algorithm, auth.sequence) == (wlan.WLAN_AUTH_OPEN, 1)

    assert isinstance(assoc, wlan.AssociationRequest)
    assert (assoc.source, assoc.target) == (ME, BSSID)
    assert assoc.capability_information == 0x0011  # ESS + privacy
    assert assoc.elements[wlan.WLAN_EID_SSID] == SSID_HEX.encode()
    assert wlan.WLAN_EID_SUPP_RATES in assoc.elements
    assert wlan.WLAN_EID_RSN in assoc.elements
    assert tap.ipv6_disabled


def test_open_network_has_no_rsn_and_no_privacy_bit():
    sta, monitor, _ = make_station(key=None)

    async def main():
        await connected(sta, monitor)
        async with sta.connect():
            pass

    run(main())
    assoc = monitor.sent[1]
    assert assoc.capability_information == 0x0001
    assert wlan.WLAN_EID_RSN not in assoc.elements


def test_leaving_sends_deauthentication():
    sta, monitor, _ = make_station()

    async def main():
        await connected(sta, monitor)
        async with sta.connect():
            pass

    run(main())
    last = monitor.sent[-1]
    assert isinstance(last, wlan.DeauthenticationFrame)
    assert (last.source, last.target, last.bssid) == (ME, BSSID, BSSID)


def test_lost_frame_is_retried(monkeypatch):
    monkeypatch.setattr(wlan.MonitorStation, "HANDSHAKE_TIMEOUT", 0.05)
    sta, monitor, _ = make_station()

    async def main():
        async def late_answer():
            await trio.sleep(0.08)  # the first attempt is already over
            monitor.feed(auth_response())
            monitor.feed(assoc_response())

        async with trio.open_nursery() as nursery:
            nursery.start_soon(late_answer)
            async with sta.connect():
                pass

    run(main())
    auths = [f for f in monitor.sent if isinstance(f, wlan.AuthenticationFrame)]
    assert len(auths) >= 2


def test_no_response_raises(monkeypatch):
    monkeypatch.setattr(wlan.MonitorStation, "HANDSHAKE_TIMEOUT", 0.01)
    monkeypatch.setattr(wlan.MonitorStation, "HANDSHAKE_ATTEMPTS", 2)
    sta, monitor, _ = make_station()

    async def main():
        async with sta.connect():
            pass

    with pytest.raises(ConnectionError, match="authentication"):
        run(main())
    assert len(monitor.sent) == 2


def test_refused_authentication_raises():
    sta, monitor, _ = make_station()

    async def main():
        monitor.feed(auth_response(status=1))
        async with sta.connect():
            pass

    with pytest.raises(ConnectionError, match="status code 1"):
        run(main())


def test_refused_association_raises():
    sta, monitor, _ = make_station()

    async def main():
        monitor.feed(auth_response())
        monitor.feed(assoc_response(status=17))
        async with sta.connect():
            pass

    with pytest.raises(ConnectionError, match="status code 17"):
        run(main())


def test_frames_from_other_stations_are_not_taken_as_the_response():
    sta, monitor, _ = make_station()

    async def main():
        other = auth_response()
        other.source = wlan.MACAddress("aa:bb:cc:dd:ee:ff")
        monitor.feed(other)
        await connected(sta, monitor)
        async with sta.connect():
            pass

    run(main())


async def run_connected(sta, monitor, body):
    await connected(sta, monitor)
    async with sta.connect():
        await body()


def test_control_port_frame_becomes_an_event():
    sta, monitor, tap = make_station()
    result = {}

    async def body():
        monitor.feed(host_data(b"auth-response", wlan.ETH_P_OUI))
        result["event"] = await sta.next_event()

    run(run_connected(sta, monitor, body))
    event = result["event"]
    assert isinstance(event, wlan.CustomFrameEvent)
    assert event.address == BSSID
    assert event.data == b"auth-response"
    assert tap.written == []


def test_ip_frame_goes_to_the_tap():
    sta, monitor, tap = make_station()

    async def body():
        monitor.feed(host_data(b"payload", wlan.ETH_P_IP))
        await trio.sleep(0.05)

    run(run_connected(sta, monitor, body))
    assert len(tap.written) == 1
    ethernet = wlan.EthernetFrame()
    ethernet.decode(tap.written[0])
    assert (ethernet.protocol, ethernet.payload) == (wlan.ETH_P_IP, b"payload")
    assert ethernet.target == ME


def test_broadcast_frame_is_accepted():
    sta, monitor, tap = make_station()
    broadcast = wlan.MACAddress("ff:ff:ff:ff:ff:ff")

    async def body():
        monitor.feed(host_data(b"hello", wlan.ETH_P_IP, target=broadcast))
        await trio.sleep(0.05)

    run(run_connected(sta, monitor, body))
    assert len(tap.written) == 1


def test_frames_for_other_stations_and_garbage_are_ignored():
    sta, monitor, tap = make_station()
    other = wlan.MACAddress("02:00:00:00:00:99")
    wrong_key = host_data(b"x", wlan.ETH_P_IP, key=bytes(16))

    async def body():
        monitor.feed(host_data(b"x", wlan.ETH_P_IP, target=other))
        monitor.feed(wrong_key)  # fails the CCMP check
        monitor.feed(host_data(b"after", wlan.ETH_P_OUI))
        event = await sta.next_event()
        assert event.data == b"after"  # the receive loop survived

    run(run_connected(sta, monitor, body))
    assert tap.written == []


def test_action_frames_only_from_the_host_become_events():
    sta, monitor, _ = make_station()
    result = {}

    async def body():
        stranger = wlan.ActionFrame()
        stranger.source = wlan.MACAddress("aa:bb:cc:dd:ee:ff")
        stranger.action = b"stranger"
        host = wlan.ActionFrame()
        host.source = BSSID
        host.action = b"advert"
        monitor.feed(stranger)
        monitor.feed(host)
        result["event"] = await sta.next_event()

    run(run_connected(sta, monitor, body))
    event = result["event"]
    assert isinstance(event, wlan.ActionFrameEvent)
    assert event.frame.action == b"advert"
    assert event.frequency == wlan.Channels[CHANNEL]
    assert wlan.map_frequency(event.frequency) == CHANNEL


def test_deauthentication_from_the_host_becomes_a_disassociation_event():
    sta, monitor, _ = make_station()
    result = {}

    async def body():
        frame = wlan.DeauthenticationFrame()
        frame.source = BSSID
        frame.target = ME
        frame.bssid = BSSID
        monitor.feed(frame)
        result["event"] = await sta.next_event()

    run(run_connected(sta, monitor, body))
    assert isinstance(result["event"], wlan.DisassociationEvent)
    assert result["event"].address == BSSID


def test_custom_frames_are_sent_encrypted_to_the_host():
    sta, monitor, _ = make_station()

    async def body():
        await sta.send_custom_frame(BSSID, b"first")
        await sta.send_custom_frame(BSSID, b"second")

    run(run_connected(sta, monitor, body))
    data = [f for f in monitor.sent if isinstance(f, wlan.DataFrame)]
    assert len(data) == 2
    assert data[1].nonce == data[0].nonce + 1

    sent = over_the_air(data[0])
    assert sent.tods and sent.protected and sent.keyid == 0
    assert (sent.target, sent.source, sent.bssid) == (BSSID, ME, BSSID)
    sent.decrypt(KEY)
    snap = wlan.SNAPHeader()
    snap.decode(sent.payload)
    assert (snap.protocol, snap.payload) == (wlan.ETH_P_OUI, b"first")


def test_frames_from_the_tap_are_sent_and_garbage_is_skipped():
    sta, monitor, tap = make_station()
    broadcast = wlan.MACAddress("ff:ff:ff:ff:ff:ff")

    async def body():
        tap.feed(b"\x01")  # too short to be an ethernet frame
        ethernet = wlan.EthernetFrame()
        ethernet.target = broadcast
        ethernet.source = ME
        ethernet.protocol = wlan.ETH_P_IP
        ethernet.payload = b"ip"
        tap.feed(ethernet.encode())
        await trio.sleep(0.05)

    run(run_connected(sta, monitor, body))
    data = [f for f in monitor.sent if isinstance(f, wlan.DataFrame)]
    assert len(data) == 1
    assert data[0].keyid == 1  # broadcast uses the group key
    sent = over_the_air(data[0])
    sent.decrypt(KEY)
    snap = wlan.SNAPHeader()
    snap.decode(sent.payload)
    assert (snap.protocol, snap.payload) == (wlan.ETH_P_IP, b"ip")


def test_address_helpers_go_to_the_tap():
    sta, monitor, tap = make_station()
    mac = wlan.MACAddress("98:b6:e9:03:44:78")

    async def main():
        await sta.add_address("169.254.1.2", "169.254.1.255")
        await sta.add_neighbor("169.254.1.1", mac)
        await sta.remove_neighbor("169.254.1.1", mac)
        await sta.set_authorized()

    run(main())
    assert tap.addresses == [("169.254.1.2", "169.254.1.255", 24)]
    assert tap.neighbors == [("add", "169.254.1.1", mac),
                             ("remove", "169.254.1.1", mac)]
