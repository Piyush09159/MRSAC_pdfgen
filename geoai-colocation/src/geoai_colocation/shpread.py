"""Pure-Python reader for point shapefiles (.shp + .dbf)."""
import struct

def read_dbf(path, encoding="utf-8"):
    with open(path, "rb") as f:
        hdr = f.read(32)
        n, hlen, rlen = struct.unpack("<IHH", hdr[4:12])
        fields = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D: break
            name = d[:11].split(b"\0")[0].decode("ascii", "replace")
            fields.append((name, chr(d[11]), d[16], d[17]))
        f.seek(hlen)
        rows = []
        for _ in range(n):
            rec = f.read(rlen)
            if not rec or rec[0:1] == b"*":
                rows.append(None); continue
            pos, row = 1, {}
            for name, t, ln, dec in fields:
                raw = rec[pos:pos+ln]; pos += ln
                v = raw.decode(encoding, "replace").strip()
                if t in "NF":
                    try: v = float(v) if (dec or "." in v) else int(v)
                    except ValueError: v = None
                row[name] = v
            rows.append(row)
    return fields, rows

def read_points(shp):
    pts = []
    with open(shp, "rb") as f:
        f.seek(100)
        while True:
            h = f.read(8)
            if len(h) < 8: break
            _, clen = struct.unpack(">ii", h)
            c = f.read(clen * 2)
            st = struct.unpack("<i", c[:4])[0]
            if st in (1, 11, 21):
                x, y = struct.unpack("<dd", c[4:20]); pts.append((x, y))
            elif st in (8, 18, 28):  # multipoint -> first point
                npts = struct.unpack("<i", c[36:40])[0]
                pts.append(struct.unpack("<dd", c[40:56]) if npts else None)
            else:
                pts.append(None)
    return pts

def read(base):
    fields, rows = read_dbf(base + ".dbf")
    pts = read_points(base + ".shp")
    return fields, [dict(r, _x=p[0], _y=p[1]) if (r and p) else None for r, p in zip(rows, pts)]
