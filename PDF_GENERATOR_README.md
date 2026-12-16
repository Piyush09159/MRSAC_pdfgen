# One-click school PDF generator

This export no longer depends on Chrome, a browser, Leaflet, or the interactive map. It is a normal Python program that reads three CSV files, downloads/caches satellite tiles directly, and creates one landscape A4 PDF per school.

Python 3.10 or newer is required. The CSVs and this generator are portable: copy the `data` folder, `generate_school_pdfs.py`, `requirements.txt`, and `Generate PDFs.bat` to another laptop.

## Command centre on Windows

1. Put the three CSV files in the `data` folder.
2. Install the requirements once with `python -m pip install -r requirements.txt`.
3. Double-click `command_center.pyw`.
4. The dashboard opens with the full map_v11 workspace, all schools and Anganwadis, mapping records, a school selector, zoom control, PDF preview, and download button. The map and command panel are served as one integrated page; map_v11 is not launched separately.

The batch section contains a checkbox for every school. Use `Select all` or choose individual schools, then download the selected PDFs as a ZIP. `Download all` exports every school as a ZIP. Both batch actions show the completed count, current school, and a progress bar.

You can also start it from a terminal with `python command_center.py`. It opens at `http://127.0.0.1:8765`.

Chrome is not used. Map tiles are cached in `.map_cache`, so later runs are faster and can reuse previously downloaded areas.

## CSV format

`data/schools.csv`

```csv
school_id,school_name,lat,lon
27260507801,Z.P.P.SCHOOL PARGAON MAULA,19.1234,74.7654
```

`data/anganwadis.csv`

```csv
anganwadi_id,anganwadi_name,lat,lon
27522120613,Pargaon Maula Gaythan,19.1235,74.7656
```

`data/mappings.csv`

```csv
school_id,anganwadi_id,status
27260507801,27522120613,CONFIRMED_INSIDE
```

The mapping rule is the agreed rule: confirmed mappings are included; review mappings are included only when that school also has at least one confirmed mapping; review-only schools remain unmapped. Other statuses are excluded.

The output filename is exactly:

`UDISE_ID_SCHOOL_NAME.pdf`

To export only selected schools from a command prompt:

```text
py -3 generate_school_pdfs.py --school 27261501705 --school 27260511407 --school 27260505501
```

The command-line generator remains available for batch exports, but the command centre is the normal workflow.

An internet connection is needed the first time a new map area is exported. The exporter uses a real imagery level that is available for this area and rejects the provider's "Map data not yet available" placeholder tiles. If imagery cannot be reached, the PDF is still generated with a clean neutral map background and all pins, lines, and cards.
