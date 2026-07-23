# RAG frontend (React + Vite)

Not meant to be run standalone — see the top-level README.

Dev workflow:
```bash
npm install
npm run dev       # localhost:5173, proxies /api -> localhost:8000
```

Production build (used by the docker-compose frontend service):
```bash
npm run build     # outputs to dist/
```
