# DocuPerfect HD API (Render Free)

This is the processing backend for the Cloudflare Pages frontend.

## Deploy to Render
1. Create a GitHub repository named `docuperfect-api`.
2. Upload the contents of this `backend` folder to the repository root (not the parent folder).
3. In Render, choose **New > Web Service**, connect the GitHub repository.
4. Set Runtime to Python, Build Command `pip install -r requirements.txt`, Start Command `uvicorn app:app --host 0.0.0.0 --port $PORT`.
5. Choose the **Free** instance and deploy.
6. Test `https://YOUR-SERVICE.onrender.com/health`; it should return JSON with `"status":"ok"`.

The API has CORS enabled for the static Cloudflare frontend. It does not store uploaded documents.
Free Render services sleep after 15 minutes without inbound traffic and can take about a minute to wake. Free services have monthly usage limits. They are for testing/hobby use, not guaranteed production uptime.

## API
POST `/api/correct`
Multipart fields:
- `file`: image or PDF
- `enhance`: natural | document | none
- `upscale`: true | false

Returns a ZIP containing corrected PNG page(s) and `processing_report.json`.

## Detection note
The page detector uses OpenCV GrabCut segmentation plus geometric quadrilateral fitting. It is not an OCR or generative-AI model and cannot guarantee correct detection for every background or lighting condition. If detection is uncertain, it returns the original page rather than making a risky crop.
