"""Клиент простоя против поддельного композитора: тот же протокол, что у Hyprland, по паре сокетов."""
import socket
import struct
import time

from jarvis import idle


def read_msgs(sock, count):
    out, buf = [], b""
    while len(out) < count:
        buf += sock.recv(4096)
        while len(buf) >= 8:
            obj, word = struct.unpack_from("<II", buf)
            size = word >> 16
            if len(buf) < size:
                break
            out.append((obj, word & 0xFFFF, buf[8:size]))
            buf = buf[size:]
    return out


def wait(cond, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def global_(name, iface, version):
    return idle.msg(idle.REGISTRY, 0, struct.pack("<I", name) + idle.wl_str(iface) + struct.pack("<I", version))


def start(globals_):
    client, server = socket.socketpair()
    w = idle.IdleWatch(300, connect=lambda: client, retry=0)
    assert read_msgs(server, 2) == [(1, 1, struct.pack("<I", idle.REGISTRY)), (1, 0, struct.pack("<I", idle.SYNC))]
    server.sendall(b"".join(global_(*g) for g in globals_) + idle.msg(idle.SYNC, 0, struct.pack("<I", 1)))
    return w, server


def test_idle_and_back():
    w, server = start([(1, "wl_compositor", 6), (7, "wl_seat", 9), (12, "ext_idle_notifier_v1", 2)])
    bind_seat, bind_notifier, get = read_msgs(server, 3)
    assert bind_seat[:2] == (idle.REGISTRY, 0) and bind_seat[2].endswith(struct.pack("<II", 1, idle.SEAT))
    assert struct.unpack_from("<I", bind_seat[2])[0] == 7
    assert struct.unpack_from("<I", bind_notifier[2])[0] == 12 and b"ext_idle_notifier_v1" in bind_notifier[2]
    assert get == (idle.NOTIFIER, 1, struct.pack("<III", idle.NOTE, 300_000, idle.SEAT))
    assert wait(lambda: w.ok) and not w.idle
    server.sendall(idle.msg(idle.NOTE, 0))  # idled
    assert wait(lambda: w.idle)
    server.sendall(idle.msg(idle.NOTE, 1))  # resumed
    assert wait(lambda: not w.idle)
    server.close()
    assert wait(lambda: not w.ok)


def start_inputs(version):
    client, server = socket.socketpair()
    w = idle.IdleWatch(3, connect=lambda: client, retry=0, inputs=True)
    read_msgs(server, 2)
    server.sendall(global_(7, "wl_seat", 9) + global_(12, "ext_idle_notifier_v1", version) + idle.msg(idle.SYNC, 0, struct.pack("<I", 1)))
    return w, server


def test_input_only_watch_ignores_inhibitors():
    """Сел за компьютер, пока играет видео: простой по одному вводу (v2), запрет простоя от браузера не мешает."""
    w, server = start_inputs(2)
    _seat, bind_notifier, get = read_msgs(server, 3)
    assert bind_notifier[2].endswith(struct.pack("<II", 2, idle.NOTIFIER))
    assert get == (idle.NOTIFIER, 2, struct.pack("<III", idle.NOTE, 3000, idle.SEAT))
    assert wait(lambda: w.ok)
    assert w.idle  # ввода ещё не было видно: «сел за компьютер» не выдумываем (ревью 26.11)
    server.sendall(idle.msg(idle.NOTE, 1))  # resumed
    assert wait(lambda: not w.idle)


def test_input_only_watch_needs_v2():
    w, server = start_inputs(1)
    server.settimeout(1)
    assert server.recv(4096) == b"" and not w.ok  # ничего не привязал и закрыл сокет: v1 считает простоем и видео


def test_events_split_across_reads_are_still_parsed():
    w, server = start([(7, "wl_seat", 9), (12, "ext_idle_notifier_v1", 1)])
    read_msgs(server, 3)
    data = idle.msg(idle.NOTE, 0)
    server.sendall(data[:3])
    time.sleep(0.05)
    server.sendall(data[3:])
    assert wait(lambda: w.idle)


def test_compositor_without_the_protocol_means_never_idle():
    w, server = start([(7, "wl_seat", 9)])
    assert wait(lambda: not w.ok, 0.3) and not w.idle


def test_no_wayland_at_all_is_not_fatal():
    def fail():
        raise FileNotFoundError("нет сокета")

    w = idle.IdleWatch(300, connect=fail, retry=0)
    time.sleep(0.05)
    assert not w.ok and not w.idle
