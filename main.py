from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from app.services.gemini_service import GeminiService

app = FastAPI()
gemini_service = GeminiService()

app.mount('/static', StaticFiles(directory='static'), name='static')


class LearningPlanRequest(BaseModel):
    learning_goals: str = ''


@app.get('/')
async def index():
    return FileResponse('static/index.html')


@app.post('/predict')
async def build_learning_plan(data: LearningPlanRequest):
    learning_goals = data.learning_goals

    if not learning_goals:
        raise HTTPException(status_code=400, detail='No learning goals provided')

    prediction = gemini_service.build_learning_plan(learning_goals)
    return {'prediction': prediction}


if __name__ == '__main__':
    uvicorn.run('main:app', host='127.0.0.1', port=5000, reload=True)
