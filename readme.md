## How run 
```sh
docker compose up -d --build 

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --log-level info
```


# Test
```sh
curl -X POST http://localhost:8000/ingest   -F "file=@app/data/zxc.xlsx" | jq .

curl -X POST http://localhost:8000/ingest -F "file=@repo/app/data/asd.csv" | jq .
```
