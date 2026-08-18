from fastapi import FastAPI
from pydantic import BaseModel

#初始化应用
app=FastAPI(title="RAG问答系统接口",version="1.0")

#GET接口：路径参数传参
@app.get("/hello/{name}",summary="打招呼测试接口")
def hello(name:str):
    return{"code":200,"message":f"你好，{name}"}

#POST测试问答接口:请求体模型
class QuestionRequest(BaseModel):
    question:str
    top_k:int=3
@app.post("/qa/test",summary="测试问答接口")
def test_qa(req:QuestionRequest):
    return{
        "code":200,
        "question":req.question,
        "answer":"这是测试回答",
        "sources":["片段1","片段2"]
    }