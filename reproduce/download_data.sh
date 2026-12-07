#!/bin/bash
# Download and verify the public datasets used by the reproduction scripts.
#
# Usage: reproduce/download_data.sh <chammi|pbmc|so2sat|bsccm> --root <dir>  (bsccm: needs DRYAD_TOKEN)
#   --root  data root, i.e. paths.base_data_path of your paths config
#
# Layout produced under <root> (what the dataset loaders expect):
#   CHAMMI/{Allen,HPA,CP}/{enriched_meta.csv,crops/}
#   PBMC/{Training,Test}/
#   So2Sat/{training,validation,testing}.h5
#   BSCCM/{BSCCM_global_metadata.json,BSCCM_index.csv,BSCCM_surface_markers.csv,BSCCM_images.zarr}
# Archives are kept in <root>/downloads; a verified archive is not downloaded again.
set -euo pipefail

DATASET=${1:-}
[[ ${2:-} == --root ]] || { echo "Usage: $0 <chammi|pbmc|so2sat|bsccm> --root <data dir>" >&2; exit 1; }
ROOT=${3:?--root needs a directory}
DL="$ROOT/downloads"
mkdir -p "$DL"

# Verify <file> against <algo> checksum <sum>; returns non-zero on mismatch or missing file.
verified() { [[ -f $1 ]] && echo "$3  $1" | "${2}sum" -c --status -; }

case "$DATASET" in
chammi)
    # Zenodo record 7988357 (CC BY 4.0)
    ARCHIVE="$DL/CHAMMI.tar.gz"
    MD5=fe52ad9f1d05e2aa31526fbe0f4c83dd
    if ! verified "$ARCHIVE" md5 "$MD5"; then
        wget -c -O "$ARCHIVE" "https://zenodo.org/api/records/7988357/files/CHAMMI.tar.gz/content"
        verified "$ARCHIVE" md5 "$MD5" || { echo "CHAMMI checksum mismatch: $ARCHIVE" >&2; exit 1; }
    fi
    if [[ ! -f $ROOT/CHAMMI/CP/enriched_meta.csv ]]; then tar xzf "$ARCHIVE" -C "$ROOT"; fi
    # With REPRO_STAGE_DIR set, jobs unpack these shards into node-local storage (reproduce/slurm/stage.sh):
    # reading CHAMMI's 220k small files from a shared file system every epoch is I/O-bound (~120 ms/file).
    SHARDS="$ROOT/CHAMMI_shards"
    if [[ ! -f $SHARDS/MANIFEST ]]; then
        TMP=$(mktemp -d "$ROOT/chammi_shards_tmp.XXXX")
        (cd "$ROOT" && find CHAMMI -type f | sort > "$TMP/files.txt")
        split -n r/32 -d -a 2 "$TMP/files.txt" "$TMP/list_"
        ls "$TMP"/list_* | xargs -P 32 -I{} sh -c 'tar -cf "{}.tar" -C "$0" -T "{}"' "$ROOT"
        for f in "$TMP"/list_*.tar; do mv "$f" "$TMP/part_${f##*list_}"; done
        rm "$TMP"/list_*
        echo "files $(wc -l < "$TMP/files.txt")" > "$TMP/MANIFEST"
        mv "$TMP" "$SHARDS"
    fi
    ;;
pbmc)
    # ETH Research Collection (CC BY-SA 4.0); the API rate-limits non-browser user agents.
    ARCHIVE="$DL/DeepPhenotype_PBMC_ImageSet_YSeverin.zip"
    MD5=b094f3e99d485ad29812acaba92925fd
    if ! verified "$ARCHIVE" md5 "$MD5"; then
        curl -sSL -C - -A "Mozilla/5.0 (X11; Linux x86_64)" -o "$ARCHIVE" \
            "https://www.research-collection.ethz.ch/server/api/core/bitstreams/8689d69b-d916-4c8e-9b3f-2981c512b70b/content"
        verified "$ARCHIVE" md5 "$MD5" || { echo "PBMC checksum mismatch: $ARCHIVE" >&2; exit 1; }
    fi
    if [[ ! -d $ROOT/PBMC/Training ]]; then
        TMP=$(mktemp -d "$ROOT/pbmc_tmp.XXXX")
        unzip -q "$ARCHIVE" -d "$TMP"
        mv "$TMP/DeepPhenotype_PBMC_ImageSet_YSeverin" "$ROOT/PBMC"
        rmdir "$TMP"
    fi
    ;;
so2sat)
    # So2Sat LCZ42 city split, mediaTUM 1483140 (CC BY 4.0); the share password is public.
    mkdir -p "$ROOT/So2Sat"
    RSYNC_PASSWORD=m1483140 rsync -a --partial rsync://m1483140@dataserv.ub.tum.de/m1483140/ "$ROOT/So2Sat/"
    (cd "$ROOT/So2Sat" && sha512sum -c checksums.sha512)
    # The loader caches normalisation statistics next to the h5 files.
    chmod u+w "$ROOT/So2Sat"
    ;;
bsccm)
    # Dryad (CC0), full version (not -tiny/-coherent), via the bsccm package (pip install bsccm).
    # Dryad serves downloads only with an API token (datadryad.org: account, API); pass it as
    # DRYAD_TOKEN. The package downloads 211 GB of chunks into <root>, joins and extracts them
    # to <root>/BSCCM/ and deletes the archive; this needs about three times that space at peak.
    [[ -n ${DRYAD_TOKEN:-} ]] || { echo "Set DRYAD_TOKEN to your Dryad API token" >&2; exit 1; }
    python -c 'import os, sys, bsccm; bsccm.download_dataset(sys.argv[1], tiny=False, coherent=False, token=os.environ["DRYAD_TOKEN"])' "$ROOT"
    for f in BSCCM_global_metadata.json BSCCM_index.csv BSCCM_surface_markers.csv BSCCM_images.zarr; do
        [[ -e $ROOT/BSCCM/$f ]] || { echo "Missing $ROOT/BSCCM/$f after the download" >&2; exit 1; }
    done
    ;;
*)
    echo "Usage: $0 <chammi|pbmc|so2sat|bsccm> --root <data dir>" >&2
    exit 1
    ;;
esac
echo "$DATASET ready under $ROOT"
