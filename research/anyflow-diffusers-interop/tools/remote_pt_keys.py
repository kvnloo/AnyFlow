"""List tensor keys/shapes of a remote torch .pt (zip) checkpoint using HTTP range requests only."""
import io, json, pickle, sys, urllib.request, zipfile

class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.pos = 0
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers['Content-Length']); self.url = r.url
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})
        with urllib.request.urlopen(req) as r: data = r.read()
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

class T:
    def __init__(self, shape, dtype): self.shape, self.dtype = shape, dtype

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == '_rebuild_tensor_v2':
            return lambda storage, off, size, stride, *a: T(tuple(size), storage)
        if mod == 'collections' and name == 'OrderedDict':
            import collections; return collections.OrderedDict
        if mod == 'torch':
            return name
        return lambda *a, **k: (mod, name)
    def persistent_load(self, pid):
        return pid[1] if isinstance(pid, tuple) else pid

url = sys.argv[1]
f = io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20)
z = zipfile.ZipFile(f)
pkl = [n for n in z.namelist() if n.endswith('data.pkl')][0]
obj = U(io.BytesIO(z.read(pkl))).load()
out = {}
for top, sd in obj.items():
    if isinstance(sd, dict):
        out[top] = {k: [list(v.shape), str(v.dtype)] for k, v in sd.items() if isinstance(v, T)}
    else:
        out[top] = repr(sd)[:200]
json.dump(out, sys.stdout)
