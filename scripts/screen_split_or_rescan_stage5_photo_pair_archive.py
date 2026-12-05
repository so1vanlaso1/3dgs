"""Apply the registered source-only photo screen to earlier released rooms."""

from pathlib import Path
from unittest.mock import patch

import cv2

import evaluate_split_or_rescan_stage5_plane_selector as archive
import select_split_or_rescan_stage5_photo_pair as screen


ROOMS = (*archive.TRANSFER, archive.FLORAL)
OUT = screen.OUT / 'earlier_rooms'
read, sha, freeze, require = screen.read, screen.sha, screen.freeze, screen.require


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    first_panel = screen.OUT / 'pair_selection.json'
    require(read(first_panel)['pair'] is None, 'The first panel already selected a pair')
    sources = archive.inputs()
    inputs = {}
    references = [Path(__file__), Path(screen.__file__), first_panel, archive.OUT / 'arm_scores.json']
    for n, name in enumerate(ROOMS, 1):
        source, matrix = sources[name]
        choices = matrix / 'choices.json'
        case = read(choices)['cases']['residual_targeted'].replace('C', 'D')
        key = tuple(source.roles)[case.index('D')]
        control = archive.plane.OUT if name == archive.FLORAL and case == 'DA' else archive.OUT / name / case
        require((control / 'score_release.json').is_file(), 'No released matching plane arm')
        inputs[n] = (source, matrix, case, key)
        references.extend((matrix / 'protocol.json', choices, control / 'score_release.json'))

    freeze(OUT / 'registration.json', {
        'development_only': True, 'order': ROOMS, 'first_panel': 'Lamp and bedding produced no qualifying pair.',
        'scope': 'Screen earlier released plane arms in their archived transfer order, then Floral. Use the '
                 'archived residual-targeted fixture on each room. Skip school-library, which has a 12/12 '
                 'fixed comparator and a 12/12 plane control. Keep the source rule and comparison unchanged.',
        'sha256': {p.as_posix(): sha(p) for p in references},
    })
    native_localize = screen.localize

    def localize(source, rank, directory, key, frames):
        # Stage descriptors in an isolated tree for the original localization helper.
        fit = source.out / 'fit_only'
        staged = OUT / f'rank{rank:02d}_screen/fit_source/fit_only'
        for path in (fit / 'features.db', next(fit.glob('query_features_*.db'))):
            screen.joint.copy_verified(path, staged / path.name)
        return native_localize(source, rank, directory, key, frames)

    results = {}
    selected = None
    with patch.multiple(screen, ROOT=OUT, OUT=OUT, inputs=inputs.__getitem__, localize=localize):
        for n, name in enumerate(ROOMS, 1):
            packet = screen.screen(n)
            path = OUT / f'rank{n:02d}/source_screen.json'
            results[name] = {'path': path.as_posix(), 'sha256': sha(path)}
            if packet['selected_pair']:
                selected = {'room': name, 'pair': packet['selected_pair'], 'case': packet['case']}
                break
    freeze(OUT / 'pair_selection.json', {'selection': selected, 'screens': results,
                                       'registration_sha256': sha(OUT / 'registration.json')})


if __name__ == '__main__':
    main()
