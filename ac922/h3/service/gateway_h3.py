"""Authenticated HTTPS mount for H3 JSON requests and local native artifacts."""
import hmac
from pathlib import Path
import re

from fastapi import HTTPException, Request
from starlette.responses import FileResponse, Response
import httpx

TOKEN_FILE = Path('/home/debian/research/api-facade-20261101/secrets/api-token')
UPSTREAM = 'http://127.0.0.1:8765'
JOBS = Path('/home/debian/research/h3-service/data/jobs')
ARTIFACT = re.compile(r'v1/jobs/([A-Za-z0-9_-]+)/artifact\Z')
MAX_BODY = 21 << 20


def install_h3_routes(app, load_user_keys):
    @app.api_route('/h3/{path:path}', methods=['GET', 'POST'])
    async def h3_proxy(path: str, request: Request):
        auth = request.headers.get('authorization', '')
        supplied = auth[7:] if auth.lower().startswith('bearer ') else request.headers.get('x-api-key', '')
        if not supplied or not any(hmac.compare_digest(supplied, key) for key in load_user_keys()):
            raise HTTPException(401, 'API key required')
        headers = {'X-API-Token': TOKEN_FILE.read_text().strip()}
        for key in ('content-type', 'idempotency-key'):
            if key in request.headers:
                headers[key] = request.headers[key]
        match = ARTIFACT.fullmatch(path) if request.method == 'GET' else None
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60, read=600), trust_env=False) as client:
                if match:
                    reply = await client.get(f'{UPSTREAM}/v1/jobs/{match.group(1)}', headers=headers)
                    if reply.status_code != 200:
                        return Response(reply.content, status_code=reply.status_code, media_type='application/json')
                    row = reply.json()
                    if row.get('stage') != 'done' or not row.get('artifact'):
                        raise HTTPException(404, 'completed video is unavailable')
                    artifact = Path(row['artifact']).resolve()
                    if not artifact.is_relative_to((JOBS / match.group(1)).resolve()) or not artifact.is_file():
                        raise HTTPException(404, 'video is unavailable')
                    return FileResponse(artifact, media_type='video/mp4', filename=artifact.name)
                if int(request.headers.get('content-length', '0')) > MAX_BODY:
                    raise HTTPException(413, 'request body is too large')
                body = await request.body()
                if len(body) > MAX_BODY:
                    raise HTTPException(413, 'request body is too large')
                reply = await client.request(request.method, f'{UPSTREAM}/{path}', content=body,
                                             params=request.query_params, headers=headers)
                return Response(reply.content, status_code=reply.status_code,
                                media_type=reply.headers.get('content-type', 'application/json'))
        except httpx.HTTPError:
            raise HTTPException(503, 'H3 service is unavailable')
