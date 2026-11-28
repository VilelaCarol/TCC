"""
Ponto de referência da pessoa avaliada em quadros do YouTube Faces.

O YouTube Faces fornece, para cada pessoa, o arquivo
`frame_images_DB/<Pessoa>.labeled_faces.txt`, com uma linha por quadro:

    <Pessoa>\\<video>\\<quadro>.jpg,0,x,y,largura,altura,...

em que (x, y) é o CENTRO do rosto da pessoa rotulada (conferido contra o
YOLOv8-Face: em quadros de um rosto só, o centro anotado fica a ~5 px do centro
detectado; tomando (x, y) como canto, a distância seria ~56 px).

Quando o quadro tem mais de um rosto, o AdaFaceVerifier escolhe o detectado mais
próximo desse ponto (regra `face_select: central` com `ref_point`). Nos quadros
manipulados, usa-se a anotação do quadro-alvo original: o FaceFusion devolve o
quadro com a mesma geometria.
"""
import os

_cache = {}


def _load(db_dir, person):
    key = (db_dir, person)
    if key not in _cache:
        ann = {}
        path = os.path.join(db_dir, person + ".labeled_faces.txt")
        if os.path.exists(path):
            for line in open(path, errors="ignore"):
                parts = line.strip().split(",")
                if len(parts) >= 6:
                    ann[parts[0].replace("\\", "/")] = (float(parts[2]), float(parts[3]))
        _cache[key] = ann
    return _cache[key]


def ponto_ytf(frame_path):
    """(x, y) do centro do rosto anotado para `frame_path`, ou None se não houver."""
    p = os.path.normpath(os.path.abspath(frame_path))
    vid_dir = os.path.dirname(p)
    person_dir = os.path.dirname(vid_dir)
    db_dir = os.path.dirname(person_dir)
    person = os.path.basename(person_dir)
    rel = f"{person}/{os.path.basename(vid_dir)}/{os.path.basename(p)}"
    return _load(db_dir, person).get(rel)
