"""Serve only the local review preview, with browser byte-range support."""
from pathlib import Path
from flask import Flask,send_file

app=Flask(__name__)
VIDEO=Path(__file__).resolve().parents[1]/'outputs/eye_fast_review_20261117_run01/review_179_browser.mp4'

@app.get('/review179.mp4')
def video():
    return send_file(VIDEO,mimetype='video/mp4',conditional=True)

if __name__=='__main__':
    app.run(host='127.0.0.1',port=8770,debug=False,use_reloader=False)
