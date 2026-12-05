from typing import Optional
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import UnidentifiedImageError, Image
import numpy as np
from model_knn import train, FEATURE_COLS, BASE
from ekstraksi_fitur_rgb_glcm import ekstrak_fitur_klasik

@asynccontextmanager
async def lifespan(app):
    app.state.bundle = await run_in_threadpool(train)
    yield

app = FastAPI(title='LAB-CV UTM | KNN RGB–GLCM', lifespan=lifespan)
app.mount('/dataset', StaticFiles(directory=BASE / 'dataset', check_dir=False), name='dataset')

@app.get('/')
def index():
    return FileResponse(BASE / 'index.html')

@app.get('/api/dataset')
def dataset():
    _, records, report = app.state.bundle
    return {'evaluation':report,'data':records}

@app.post('/api/retrain')
def retrain(k: Optional[int] = None):
    try:
        bundle = train(k)
    except (ValueError, OSError, KeyError) as e:
        raise HTTPException(400, str(e)) from e
    app.state.bundle = bundle
    return {'evaluation':bundle[2], 'data':bundle[1]}

def predict_bytes(content, filename, bundle):
    try:
        with Image.open(BytesIO(content)) as im:
            if im.width < 2 or im.width * im.height > 20_000_000:
                raise ValueError('Dimensi citra tidak didukung.')
        values = ekstrak_fitur_klasik(BytesIO(content))['fitur_11_lengkap']
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise HTTPException(400, 'Citra tidak valid atau melebihi 20 megapiksel.') from e
    return predict_vector(values, filename, bundle)

def predict_vector(values, filename, bundle):
    model, records, report = bundle
    x = np.round(np.asarray(values,dtype=float),4).reshape(1,-1)
    z = model.named_steps['scaler'].transform(x)
    knn = model.named_steps['knn']
    prediction = str(knn.predict(z)[0])
    dists, indices = knn.kneighbors(z)
    neighbors = [{'name':records[i]['Nama_Sampel'],'path':records[i]['Folder_Path'],'label':records[i]['Label_Kelas'],'distance':round(float(d),6),'features':{c:float(records[i][c]) for c in FEATURE_COLS}, 'z_features':dict(zip(FEATURE_COLS,model.named_steps['scaler'].transform([[float(records[i][c]) for c in FEATURE_COLS]])[0].tolist()))} for d,i in zip(dists[0],indices[0])]
    return {'filename':filename,'prediction':prediction,'k':report['k'],'features':dict(zip(FEATURE_COLS,x[0].tolist())), 'neighbors':neighbors, 'nearest_distance':neighbors[0]['distance'], 'vote_count':sum(n['label']==prediction for n in neighbors), 'z_features':dict(zip(FEATURE_COLS,z[0].tolist()))}

@app.get('/api/sample/{sample_id}')
def predict_sample(sample_id: str):
    bundle = app.state.bundle
    row = next((r for r in bundle[1] if r['No'] == sample_id), None)
    if row is None:
        raise HTTPException(404,'Sampel tidak ditemukan.')
    result = predict_vector([float(row[c]) for c in FEATURE_COLS],row['Nama_Sampel'],bundle)
    result.update({'training_sample':True,'actual_label':row['Label_Kelas']})
    return result

@app.post('/api/predict')
async def predict(file:UploadFile=File(...)):
    try:
        data = await file.read(10*1024*1024+1)
        if not data or len(data)>10*1024*1024:
            raise HTTPException(413,'File kosong atau melebihi 10 MB.')
        return await run_in_threadpool(predict_bytes,data,file.filename,app.state.bundle)
    finally:
        await file.close()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
