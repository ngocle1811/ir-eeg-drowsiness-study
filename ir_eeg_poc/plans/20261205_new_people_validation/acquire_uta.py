"""Read official ZIP directory by HTTP ranges; fetch explicitly selected members.

Does not extract arbitrary paths or download the entire multi-GB archive.
"""
import argparse, hashlib, io, json, re, struct, zlib
from pathlib import Path
import requests
import zipfile

FILE_ID='1LZU5KfJkFMj2pIkGwb3RjHDazoUfxSYQ'
SIZE=8103809654


class Remote(io.RawIOBase):
    def __init__(self):
        self.session=requests.Session();self.pos=0;self.transferred=0
        page=self.session.get('https://drive.google.com/uc',params={'export':'download','id':FILE_ID},timeout=30)
        page.raise_for_status()
        self.params=dict(re.findall(r'name="([^"]+)" value="([^"]*)"',page.text))
        if self.params.get('id')!=FILE_ID:raise RuntimeError('Unexpected public download response')
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else (self.pos+offset if whence==1 else SIZE+offset)
        return self.pos
    def read(self,n=-1):
        if n<0:n=SIZE-self.pos
        if n==0:return b''
        if not 0<=self.pos<SIZE or n>8*1024*1024:raise ValueError('Range must be bounded <=8MiB')
        end=min(SIZE,self.pos+n)-1
        r=self.session.get('https://drive.usercontent.google.com/download',params=self.params,
                           headers={'Range':f'bytes={self.pos}-{end}'},timeout=60,stream=True)
        if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {self.pos}-{end}/{SIZE}':
            detail=next(r.iter_content(4096),b'').decode(errors='replace')
            r.close()
            reason='Google Drive quota exceeded' if 'Quota exceeded' in detail else 'Server did not honor range'
            raise RuntimeError(f'{reason}: {r.status_code}')
        b=r.content
        if len(b)!=end-self.pos+1:raise RuntimeError('Incomplete range')
        self.pos+=len(b);self.transferred+=len(b)
        return b


def main():
    global FILE_ID,SIZE
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--member',action='append',default=[])
    p.add_argument('--file-id',default=FILE_ID);p.add_argument('--size',type=int,default=SIZE)
    a=p.parse_args();FILE_ID=a.file_id;SIZE=a.size;a.out.mkdir(parents=True,exist_ok=True)
    remote=Remote()
    with zipfile.ZipFile(remote) as z:
        infos=z.infolist();index=[dict(name=x.filename,bytes=x.file_size,compressed_bytes=x.compress_size,crc32=x.CRC) for x in infos]
        (a.out/'archive_index.json').write_text(json.dumps(dict(source='https://sites.google.com/view/utarldd/home',
            file_id=FILE_ID,archive_size=SIZE,members=index),indent=2),encoding='utf-8')
        print('INDEX',len(index),'members',json.dumps(index[:8]),flush=True)
        for name in a.member:
            info=z.getinfo(name)
            if info.is_dir() or info.flag_bits&1:raise ValueError('Not a supported member')
            dest=a.out/'videos'/Path(name).parent.name/Path(name).name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():raise FileExistsError(dest)
            remote.seek(info.header_offset);header=remote.read(30)
            fields=struct.unpack('<4s5H3I2H',header);assert fields[0]==b'PK\x03\x04'
            remote.seek(info.header_offset+30+fields[-2]+fields[-1])
            dec=zlib.decompressobj(-15) if info.compress_type==8 else None
            if info.compress_type not in [0,8]:raise ValueError('Unsupported ZIP compression')
            crc=0;count=0;sha=hashlib.sha256();remaining=info.compress_size
            temp=dest.with_suffix(dest.suffix+'.partial')
            with temp.open('wb') as f:
                while remaining:
                    raw=remote.read(min(8*1024*1024,remaining));remaining-=len(raw)
                    data=dec.decompress(raw) if dec else raw
                    f.write(data);crc=zlib.crc32(data,crc);count+=len(data);sha.update(data)
                if dec:
                    data=dec.flush();f.write(data);crc=zlib.crc32(data,crc);count+=len(data);sha.update(data)
            if count!=info.file_size or crc!=info.CRC:raise RuntimeError('ZIP integrity failure')
            temp.replace(dest)
            (dest.with_suffix(dest.suffix+'.provenance.json')).write_text(json.dumps(dict(member=name,
                archive_id=FILE_ID,bytes=count,sha256=sha.hexdigest(),zip_crc_verified=True),indent=2))
            print('DOWNLOADED',name,count,flush=True)
    print('TRANSFERRED',remote.transferred,flush=True)


if __name__=='__main__':main()
