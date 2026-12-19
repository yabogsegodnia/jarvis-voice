"""Заряд мыши Razer: поиск донгла в sysfs и разбор ответа, без настоящего устройства."""
import json

from jarvis import mouse, tools


def make_node(root, name, hid_id, phys):
    d = root / name / "device"
    d.mkdir(parents=True)
    (d / "uevent").write_text(f"DRIVER=hid-generic\nHID_ID={hid_id}\nHID_NAME=x\nHID_PHYS={phys}\n")


def fake_dongle(monkeypatch, tmp_path, replies):
    """Донгл, который на запрос отвечает статусами из replies: (статус, уровень)."""
    make_node(tmp_path, "hidraw0", "0003:00001532:000000B9", "usb-0000:00:14.0-5/input0")
    monkeypatch.setattr(mouse, "SYS", tmp_path)
    monkeypatch.setattr(mouse, "STATE", tmp_path / "mouse_battery.json")
    monkeypatch.setattr(mouse.os, "open", lambda path, flags: 7)
    monkeypatch.setattr(mouse.os, "close", lambda fd: None)
    monkeypatch.setattr(mouse.time, "sleep", lambda s: None)
    monkeypatch.setattr(mouse, "openrgb_pids", lambda: [])  # настоящий OpenRGB в тестах не трогаем
    sent, queue = [], list(replies)

    def ioctl(fd, req, buf):
        if req == mouse.HIDIOCSFEATURE:
            sent.append(bytes(buf))
            return 0
        status, level = queue.pop(0) if len(queue) > 1 else queue[0]
        buf[1], buf[7], buf[8], buf[10] = status, 0x07, 0x80, level
        return 0

    monkeypatch.setattr(mouse.fcntl, "ioctl", ioctl)
    return sent


def test_find_takes_interface_0_of_known_dongle(tmp_path, monkeypatch):
    make_node(tmp_path, "hidraw0", "0003:0000046D:0000C52B", "usb-1/input0")  # чужая мышь
    make_node(tmp_path, "hidraw1", "0003:00001532:000000B9", "usb-5/input1")  # тот же донгл, не тот интерфейс
    make_node(tmp_path, "hidraw2", "0003:00001532:000000B9", "usb-5/input0")
    monkeypatch.setattr(mouse, "SYS", tmp_path)
    assert mouse.find() == ("/dev/hidraw2", 0x1F)


def test_no_razer_mouse_gives_empty_line(tmp_path, monkeypatch):
    monkeypatch.setattr(mouse, "SYS", tmp_path)
    assert mouse.battery_line() == ""


def test_request_matches_openrazer_battery_query():
    r = mouse.request(0x1F, 0x07, 0x80)
    assert len(r) == 91 and r[0] == 0  # report id 0 + 90 байт
    assert (r[2], r[6], r[7], r[8]) == (0x1F, 0x02, 0x07, 0x80)
    crc = 0
    for b in r[3:89]:
        crc ^= b
    assert r[89] == crc


def test_awake_mouse_reports_percent_and_remembers_it(tmp_path, monkeypatch):
    sent = fake_dongle(monkeypatch, tmp_path, [(mouse.BUSY, 0), (mouse.OK, 163)])
    assert mouse.battery_line() == "мышь: батарейка 64%"
    assert sent and sent[0][7:9] == b"\x07\x80"
    assert json.loads((tmp_path / "mouse_battery.json").read_text())["percent"] == 64


def test_sleeping_mouse_falls_back_to_last_value(tmp_path, monkeypatch):
    fake_dongle(monkeypatch, tmp_path, [(mouse.TIMEOUT, 0)])
    assert "спит" in mouse.battery_line()
    (tmp_path / "mouse_battery.json").write_text(json.dumps({"percent": 41, "at": 1_700_000_000}))
    line = mouse.battery_line()
    assert "спит" in line and "41%" in line


def test_system_status_mentions_mouse(monkeypatch):
    monkeypatch.setattr(mouse, "battery_line", lambda: "мышь: батарейка 64%")
    assert "мышь: батарейка 64%" in tools.REGISTRY["system_status"].fn(None)
    assert "mouse" in tools.REGISTRY["system_status"].description


def test_answer_taken_by_openrgb_is_asked_again(tmp_path, monkeypatch):
    """19.11: в ответе была команда подсветки OpenRGB (0x0f/0x02), а не заряд — запрос повторяется."""
    sent = fake_dongle(monkeypatch, tmp_path, [(mouse.OK, 15)])
    replies = iter([(0x0F, 0x02), (0x07, 0x80)])
    real = mouse.fcntl.ioctl

    def ioctl(fd, req, buf):
        real(fd, req, buf)
        if req == mouse.HIDIOCGFEATURE:
            buf[7], buf[8] = next(replies, (0x07, 0x80))
        return 0

    monkeypatch.setattr(mouse.fcntl, "ioctl", ioctl)
    assert mouse.query("/dev/hidraw0", 0x1F) == 15
    assert len(sent) == 2
