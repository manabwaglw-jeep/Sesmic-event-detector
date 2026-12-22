"""
seismic/router.py
=================
FastAPI router that exposes the WaveformProcessor as HTTP endpoints.

All endpoints are prefixed with /seismic (configured in main.py).

Current endpoints
-----------------
POST /seismic/download  - Download real waveform from public FDSN service.
GET  /seismic/raw-files - List downloaded waveform files in data/raw.
POST /seismic/upload    - Upload a waveform file; returns its metadata.
POST /seismic/process   - Upload + full processing pipeline; returns PNG plot.
GET  /seismic/formats   - List supported input formats.

Design principle
----------------
Routers are thin adapters: they parse the HTTP request, call the
appropriate service/processor function, and format the response.
Heavy logic stays in processor.py and download.py.
"""

import logging
import tempfile
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from app.seismic.download import (
    DEFAULT_OUTPUT_DIR,
    WaveformDownloadError,
    download_waveform,
)
from app.seismic.processor import WaveformProcessor
from app.seismic.visualize import (
    DEFAULT_OUTPUT_DIR as PROCESSED_DIR,
    run_visualization,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Formats ObsPy can read natively (non-exhaustive list for UI purposes)
SUPPORTED_FORMATS = [
    "MiniSEED (.mseed, .miniseed)",
    "SAC (.sac)",
    "GCF (.gcf)",
    "SEISAN (.s, .seisan)",
    "GSE2 (.gse)",
    "SEGY (.segy, .sgy)",
    "SU (Seismic Unix)",
    "DATAMARK",
]


@router.get("/formats")
async def list_formats() -> dict:
    """Return a list of waveform file formats supported by the backend."""
    return {"supported_formats": SUPPORTED_FORMATS}


@router.post("/upload")
async def upload_waveform(file: UploadFile = File(...)) -> JSONResponse:
    """
    Upload a raw seismic waveform file and return its metadata.

    This endpoint does NOT apply any processing - it only reads the file
    headers so you can inspect what you have before committing to a
    processing pipeline.

    Accepts any ObsPy-supported format (MiniSEED recommended).
    """
    raw_bytes = await file.read()

    # Write to a temp file because ObsPy needs a real file path to detect
    # the format automatically.
    with tempfile.NamedTemporaryFile(
        suffix=Path(file.filename).suffix, delete=False
    ) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        proc = WaveformProcessor(tmp_path)
        proc.load()
        metadata = proc.get_metadata()
    except Exception as exc:
        logger.exception("Failed to read uploaded waveform.")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)  # Clean up temp file

    return JSONResponse(
        content={
            "filename": file.filename,
            "traces":   len(metadata),
            "metadata": metadata,
        }
    )


@router.post("/process")
async def process_waveform(
    file:        UploadFile = File(...),
    freqmin:     float      = Form(default=1.0,  description="Bandpass lower bound (Hz)"),
    freqmax:     float      = Form(default=10.0, description="Bandpass upper bound (Hz)"),
    normalize:   bool       = Form(default=True, description="Normalise amplitude to [-1,1]"),
    detrend:     bool       = Form(default=True, description="Remove DC offset / linear trend"),
) -> Response:
    """
    Upload a waveform file, apply the preprocessing pipeline, and return
    a PNG plot of the processed signal.

    Processing steps (in order)
    ---------------------------
    1. Load the waveform.
    2. Detrend (optional) - remove DC offset.
    3. Taper             - cosine taper to prevent edge artefacts.
    4. Bandpass filter   - isolate the frequency band of interest.
    5. Normalise (optional) - scale amplitude to [-1, 1].
    6. Plot              - generate and return a PNG image.

    The processed file is also saved under data/processed/ for later use.
    """
    raw_bytes = await file.read()

    with tempfile.NamedTemporaryFile(
        suffix=Path(file.filename).suffix, delete=False
    ) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        proc = WaveformProcessor(tmp_path)
        proc.load()

        # ---- Pipeline ----
        if detrend:
            proc.detrend("demean").taper()

        proc.filter(filter_type="bandpass", freqmin=freqmin, freqmax=freqmax)

        if normalize:
            proc.normalize()

        # Generate PNG plot (returned as bytes)
        image_bytes = proc.plot()

    except Exception as exc:
        logger.exception("Processing failed for file: %s", file.filename)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    # Stream the PNG directly to the browser
    return Response(content=image_bytes, media_type="image/png")


@router.post("/download")
async def download_fdsn_waveform(
    network: str = Query(default="IU", description="FDSN Network code"),
    station: str = Query(default="ANMO", description="Station code"),
    location: str = Query(default="00", description="Location identifier"),
    channel: str = Query(default="BHZ", description="Channel code"),
    starttime: str = Query(default="2019-07-06T03:20:00", description="Start time (UTC ISO)"),
    endtime: str = Query(default="2019-07-06T03:30:00", description="End time (UTC ISO)"),
    client: str = Query(default="EARTHSCOPE", description="FDSN client name"),
) -> JSONResponse:
    """
    Download a real seismic waveform from a public FDSN service (EarthScope/IRIS)
    and save it locally to backend/data/raw/ as a MiniSEED (.mseed) file.
    """
    try:
        saved_path, stream = download_waveform(
            network=network,
            station=station,
            location=location,
            channel=channel,
            starttime=starttime,
            endtime=endtime,
            client_name=client,
        )
    except WaveformDownloadError as exc:
        logger.error("Download endpoint error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error in download endpoint: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    metadata = []
    for tr in stream:
        st = tr.stats
        metadata.append({
            "network": st.network,
            "station": st.station,
            "location": st.location,
            "channel": st.channel,
            "starttime": str(st.starttime),
            "endtime": str(st.endtime),
            "sampling_rate": st.sampling_rate,
            "npts": st.npts,
            "duration_s": st.npts / st.sampling_rate if st.sampling_rate else 0.0,
            "dtype": str(tr.data.dtype),
        })

    return JSONResponse(
        content={
            "status": "success",
            "message": "Waveform downloaded successfully",
            "saved_file": str(saved_path.resolve()),
            "filename": saved_path.name,
            "traces": len(stream),
            "metadata": metadata,
        }
    )


@router.get("/raw-files")
async def list_raw_files() -> dict:
    """List all seismic waveform files currently stored in backend/data/raw/."""
    raw_dir = DEFAULT_OUTPUT_DIR
    if not raw_dir.exists():
        return {"files": []}

    files = [
        {
            "name": f.name,
            "size_bytes": f.stat().st_size,
            "extension": f.suffix,
        }
        for f in raw_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
    ]
    return {"directory": str(raw_dir.resolve()), "count": len(files), "files": files}


@router.post("/visualize")
async def trigger_visualization(
    freqmin: float = Query(default=0.1, description="Bandpass minimum frequency (Hz)"),
    freqmax: float = Query(default=5.0, description="Bandpass maximum frequency (Hz)"),
) -> dict:
    """
    Trigger generation of raw, preprocessed, and comparison waveform plots
    for the downloaded Ridgecrest seismic waveform.
    """
    try:
        results = run_visualization(freqmin=freqmin, freqmax=freqmax)
        return {
            "status": "success",
            "message": "Waveform plots generated successfully.",
            "plots": {k: v.name for k, v in results.items()},
        }
    except Exception as exc:
        logger.exception("Failed to generate waveform plots: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/plots/{plot_name}")
async def get_plot(plot_name: str) -> Response:
    """Serve a generated PNG plot from backend/data/processed/."""
    safe_name = Path(plot_name).name
    plot_file = PROCESSED_DIR / safe_name
    if not plot_file.exists() or not plot_file.is_file():
        raise HTTPException(status_code=404, detail=f"Plot '{plot_name}' not found.")
    return Response(content=plot_file.read_bytes(), media_type="image/png")


