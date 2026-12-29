"""Export the named pages of DualRangeGS.drawio to the report's vector assets."""
from pathlib import Path
import argparse
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import pymupdf
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
PAGES = 'paths overview growth exchange pairing guidance ranges projection cutoff loop meshflow'.split()


def export_page(source, dest, title):
    # Only the static page is needed. Write a conventional PDF 1.5 page for XeTeX.
    reader = PdfReader(source)
    assert len(reader.pages) == 1
    writer = PdfWriter()
    writer.add_page(reader.pages[0], excluded_keys=['/Annots', '/Tabs'])
    writer.pdf_header = "%PDF-1.5"
    writer.add_metadata({'/Title': title, '/Creator': 'diagrams.net'})
    writer.write(dest)
    with pymupdf.open(source) as original, pymupdf.open(dest) as result:
        a, b = original[0], result[0]
        assert a.rect == b.rect and a.get_text() == b.get_text()
        assert a.get_pixmap(dpi=150).digest == b.get_pixmap(dpi=150).digest, title


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drawio", type=Path, help="Absolute path to draw.io desktop executable")
    args = parser.parse_args()
    if not args.drawio.is_absolute() or not args.drawio.is_file():
        parser.error("Supply the absolute path to the draw.io executable.")
    with tempfile.TemporaryDirectory() as tmp:
        source, raw, output = [Path(tmp) / f for f in ('pages', 'pdf', 'checked')]
        for d in (source, raw, output):
            d.mkdir()
        titles = {}
        for page in ET.parse(HERE/'DualRangeGS.drawio').getroot().findall('diagram'):
            key = page.get('id')
            if key not in PAGES or key in titles:
                raise ValueError(f'Unexpected page ID {key}. Keep the original page IDs.')
            titles[key] = page.get('name')
            book = ET.Element('mxfile', host='drawio')
            book.append(page)
            ET.ElementTree(book).write(source/(key+'.drawio'), encoding='utf-8', xml_declaration=True)
        if sorted(titles) != sorted(PAGES):
            raise ValueError('Missing diagram page.')
        subprocess.run([args.drawio, '-x', '-f', 'pdf', '--crop', '-b', '4', '-o', raw, source], check=True)
        for key, title in titles.items():
            filename = key+'.pdf'
            export_page(raw/filename, output/filename, title)
        for file in output.glob('*.pdf'):
            (HERE/'assets'/file.name).write_bytes(file.read_bytes())


if __name__ == '__main__':
    main()
