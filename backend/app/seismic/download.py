"""
seismic/download.py
===================
Real seismic data acquisition module using ObsPy and FDSN web services.

What is FDSN?
-------------
The International Federation of Digital Seismograph Networks (FDSN) defines
standard web-service APIs (dataselect, station, event) used by public seismic
data centers worldwide (EarthScope/IRIS, USGS, RESIF, ORFEUS, etc.).

This module queries a public FDSN service, fetches a real seismic waveform
recorded by an active station during a real earthquake event, saves it in the
standard MiniSEED format (.mseed), and displays its metadata.

Default seismic event
---------------------
- Event: M7.1 Ridgecrest Earthquake (California)
- Station: IU.ANMO (Albuquerque, New Mexico, USA - GSN network)
- Channel: BHZ (Broadband High-gain Vertical)
- Time: 2019-07-06T03:20:00 to 2019-07-06T03:30:00 UTC (10-minute window)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# ObsPy imports
from obspy import UTCDateTime, Stream
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNException, FDSNNoDataException

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("seismic.download")

# Default output directory resolved relative to this file:
# backend/app/seismic/download.py -> backend/data/raw
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "raw"
)


class WaveformDownloadError(Exception):
    """Custom exception raised when waveform acquisition or saving fails."""
    pass


def download_waveform(
    network: str = "IU",
    station: str = "ANMO",
    location: str = "00",
    channel: str = "BHZ",
    starttime: str | UTCDateTime = "2019-07-06T03:20:00",
    endtime: str | UTCDateTime = "2019-07-06T03:30:00",
    client_name: str = "EARTHSCOPE",
    output_dir: Optional[str | Path] = None,
    filename: Optional[str] = None,
) -> tuple[Path, Stream]:
    """
    Connect to a public FDSN seismic service, download a real waveform,
    save it to disk as a MiniSEED (.mseed) file, and print its metadata.

    Parameters
    ----------
    network : str
        FDSN network code (e.g. 'IU' for Global Seismographic Network).
    station : str
        Station code (e.g. 'ANMO' for Albuquerque, NM).
    location : str
        Location identifier (often '00', '10', or '--' for empty).
    channel : str
        Instrument channel code (e.g. 'BHZ' = Broadband High-Gain Vertical).
    starttime : str or UTCDateTime
        Start of the time window (UTC).
    endtime : str or UTCDateTime
        End of the time window (UTC).
    client_name : str
        FDSN client service name (defaults to 'EARTHSCOPE', with fallback to 'IRIS').
    output_dir : str or Path, optional
        Target directory. Defaults to 'backend/data/raw/'.
    filename : str, optional
        Target filename. If omitted, an informative name is generated automatically.

    Returns
    -------
    (saved_filepath, stream) : tuple[Path, Stream]
        Path to the saved .mseed file and the loaded ObsPy Stream object.

    Raises
    ------
    WaveformDownloadError
        If network, data availability, query validation, or file writing fails.
    """
    # 1. Parse and validate time window
    try:
        start_utc = UTCDateTime(starttime)
        end_utc = UTCDateTime(endtime)
    except Exception as exc:
        raise WaveformDownloadError(
            f"Invalid timestamp format (starttime='{starttime}', endtime='{endtime}'): {exc}"
        ) from exc

    if start_utc >= end_utc:
        raise WaveformDownloadError(
            f"Start time ({start_utc}) must precede end time ({end_utc})."
        )

    # 2. Connect to FDSN service
    logger.info("Connecting to public FDSN service: '%s'...", client_name)
    try:
        client = Client(client_name)
    except Exception as exc:
        # If EARTHSCOPE is unreachable, attempt fallback to IRIS
        if client_name.upper() == "EARTHSCOPE":
            logger.warning("Failed to connect to EARTHSCOPE client (%s). Trying 'IRIS' fallback...", exc)
            try:
                client = Client("IRIS")
            except Exception as fallback_exc:
                raise WaveformDownloadError(
                    f"Network failure: Unable to connect to FDSN services (EARTHSCOPE / IRIS): {fallback_exc}"
                ) from fallback_exc
        else:
            raise WaveformDownloadError(
                f"Network failure: Unable to initialize FDSN client '{client_name}': {exc}"
            ) from exc

    # 3. Request real waveform
    query_info = f"{network}.{station}.{location}.{channel} ({start_utc} to {end_utc})"
    logger.info("Requesting waveform: %s", query_info)

    try:
        stream: Stream = client.get_waveforms(
            network=network,
            station=station,
            location=location,
            channel=channel,
            starttime=start_utc,
            endtime=end_utc,
        )
    except FDSNNoDataException as exc:
        raise WaveformDownloadError(
            f"No waveform data returned by service for query: {query_info}. "
            "Please check station availability or choose a different time range."
        ) from exc
    except FDSNException as exc:
        raise WaveformDownloadError(
            f"Invalid FDSN request or server error for {query_info}: {exc}"
        ) from exc
    except Exception as exc:
        raise WaveformDownloadError(
            f"Network/connection error while downloading waveform ({query_info}): {exc}"
        ) from exc

    if not stream or len(stream) == 0:
        raise WaveformDownloadError(f"Received empty stream for query: {query_info}")

    # 4. Resolve output destination and filename
    target_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WaveformDownloadError(
            f"Failed to create target directory '{target_dir}': {exc}"
        ) from exc

    if not filename:
        start_str = start_utc.strftime("%Y%m%d_%H%M%S")
        filename = f"{network}_{station}_{location}_{channel}_{start_str}.mseed"

    target_filepath = target_dir / filename

    # 5. Save waveform as MiniSEED
    try:
        logger.info("Saving MiniSEED waveform to: %s", target_filepath)
        stream.write(str(target_filepath), format="MSEED")
    except Exception as exc:
        raise WaveformDownloadError(
            f"File-saving error when writing MiniSEED to '{target_filepath}': {exc}"
        ) from exc

    # 6. Print formatted metadata
    _print_metadata_summary(stream, target_filepath, client_name)

    return target_filepath, stream


def _print_metadata_summary(stream: Stream, filepath: Path, service_name: str) -> None:
    """Helper to display clean, human-readable metadata in the console."""
    sep = "=" * 70
    print(f"\n{sep}")
    print("  EARTHQUAKE GUARD - SEISMIC WAVEFORM ACQUISITION SUMMARY")
    print(sep)
    print(f"  Data Source      : FDSN Web Service ({service_name})")
    print(f"  Saved File       : {filepath.resolve()}")
    print(f"  File Format      : MiniSEED (.mseed)")
    print(f"  Traces in Stream : {len(stream)}")
    print("-" * 70)

    for i, trace in enumerate(stream, start=1):
        stats = trace.stats
        duration_s = stats.npts / stats.sampling_rate if stats.sampling_rate else 0.0
        print(f"  Trace #{i} Identifier : {trace.id}")
        print(f"    - Network         : {stats.network}")
        print(f"    - Station         : {stats.station}")
        print(f"    - Location        : {stats.location if stats.location else '(none)'}")
        print(f"    - Channel         : {stats.channel}")
        print(f"    - Start Time (UTC): {stats.starttime}")
        print(f"    - End Time (UTC)  : {stats.endtime}")
        print(f"    - Sampling Rate   : {stats.sampling_rate} Hz")
        print(f"    - Number of Points: {stats.npts:,} samples")
        print(f"    - Duration        : {duration_s:.2f} seconds ({duration_s/60:.2f} min)")
        print(f"    - Data Type       : {trace.data.dtype}")
    print(f"{sep}\n")


def main() -> int:
    """Command-line interface entry point."""
    parser = argparse.ArgumentParser(
        description="Download real seismic waveform data via public FDSN services."
    )
    parser.add_argument(
        "--network", default="IU",
        help="FDSN Network code (default: IU - Global Seismographic Network)"
    )
    parser.add_argument(
        "--station", default="ANMO",
        help="Station code (default: ANMO - Albuquerque, NM, USA)"
    )
    parser.add_argument(
        "--location", default="00",
        help="Location identifier (default: 00)"
    )
    parser.add_argument(
        "--channel", default="BHZ",
        help="Channel code (default: BHZ - Broadband High-gain Vertical)"
    )
    parser.add_argument(
        "--starttime", default="2019-07-06T03:20:00",
        help="Start time in UTC ISO format (default: 2019-07-06T03:20:00 - M7.1 Ridgecrest)"
    )
    parser.add_argument(
        "--endtime", default="2019-07-06T03:30:00",
        help="End time in UTC ISO format (default: 2019-07-06T03:30:00)"
    )
    parser.add_argument(
        "--client", default="EARTHSCOPE",
        help="FDSN client name (default: EARTHSCOPE)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help=f"Directory to save waveform (default: {DEFAULT_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--filename", default=None,
        help="Optional custom output filename (default: auto-generated .mseed)"
    )

    args = parser.parse_args()

    try:
        saved_path, _ = download_waveform(
            network=args.network,
            station=args.station,
            location=args.location,
            channel=args.channel,
            starttime=args.starttime,
            endtime=args.endtime,
            client_name=args.client,
            output_dir=args.output_dir,
            filename=args.filename,
        )
        print(f"Success! Real waveform downloaded and ready at: {saved_path}")
        return 0
    except WaveformDownloadError as err:
        logger.error("Download failed: %s", err)
        print(f"\n[ERROR] Waveform download failed:\n  {err}", file=sys.stderr)
        return 1
    except Exception as unexpected:
        logger.exception("Unexpected error occurred: %s", unexpected)
        print(f"\n[UNEXPECTED ERROR] {unexpected}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
