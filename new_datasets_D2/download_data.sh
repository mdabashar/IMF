#!/usr/bin/env bash
# Download the raw files for the five additional benchmarks into data/<DS>/raw/ and check their SHA-256.
# Usage:  bash download_data.sh [MOSI MOSEI URFUNNY AVMNIST MMIMDb]     (default: all five)
# Needs:  gdown (pip install gdown), curl, tar, sha256sum.  Disk: about 22 GB (MM-IMDb alone is 15.6 GB).
# Only the files the builder reads are downloaded (not the whole MultiBench folders).
set -euo pipefail
cd "$(dirname "$0")/data"
DS=("$@"); [ ${#DS[@]} -eq 0 ] && DS=(MOSI MOSEI URFUNNY AVMNIST MMIMDb)

check() {  # check <file> <expected sha256>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" = "$2" ]; then echo "  OK  sha256 $1"; else echo "  MISMATCH sha256 $1: got $got, expected $2" >&2; return 1; fi
}

for d in "${DS[@]}"; do
  mkdir -p "$d/raw"; echo "== $d"
  case $d in
    MOSI)    # MultiBench processed CMU-MOSI (Drive folder 1uEK737LXB9jAlf9kyqRs6B9N6cDncodq)
      [ -f MOSI/raw/mosi_data.pkl ] || gdown 1_XdzdW8UNG1TTS6QcX10uhoS6N11OBit -O MOSI/raw/mosi_data.pkl
      check MOSI/raw/mosi_data.pkl 1a113ad5edc8b9b625a7e29e6b94a97ecade70494c4e022d9f7ba5affca3bbdc ;;
    MOSEI)   # MultiBench processed CMU-MOSEI (Drive folder 1A_hTmifi824gypelGobgl2M-5Rw9VWHv)
      [ -f MOSEI/raw/mosei_senti_data.pkl ] || gdown 180l4pN6XAv8-OAYQ6OrMheFUMwtqUWbz -O MOSEI/raw/mosei_senti_data.pkl
      check MOSEI/raw/mosei_senti_data.pkl 31007381c01dd346945ed8a64c7321239de5aaf1ef05bf112e952848a823186d ;;
    URFUNNY) # MultiBench processed UR-FUNNY (Drive folder 1Agzm157lciMONHOHemHRSySmjn1ahHX1)
      [ -f URFUNNY/raw/humor.pkl ] || gdown 1L5slPmYyhEVtwGyM1kgcFMjeBpXLZGT0 -O URFUNNY/raw/humor.pkl
      check URFUNNY/raw/humor.pkl def2e5f19e50d7b18fba6c9f73d8f74d788e55845758803f40c0c178b56355c8 ;;
    AVMNIST) # MultiBench avmnist.tar.gz
      [ -f AVMNIST/raw/avmnist.tar.gz ] || gdown 1KvKynJJca5tDtI5Mmp6CoRh9pQywH8Xp -O AVMNIST/raw/avmnist.tar.gz
      [ -f AVMNIST/raw/avmnist/train_labels.npy ] || tar -xzf AVMNIST/raw/avmnist.tar.gz -C AVMNIST/raw
      check AVMNIST/raw/avmnist/train_labels.npy 5dd4d822cab3e20099239bc9d433d587ae3ce00e084d191079dd30b38380b336 ;;
    MMIMDb)  # Arevalo et al. MM-IMDb features (archive.org), as used by MultiBench
      [ -f MMIMDb/raw/multimodal_imdb.hdf5 ] || curl -fL -o MMIMDb/raw/multimodal_imdb.hdf5 https://archive.org/download/mmimdb/multimodal_imdb.hdf5
      check MMIMDb/raw/multimodal_imdb.hdf5 b811772a5d175bf143246ad539ddb2395f203c8dbd1d1d9438a6081a6d63f440 ;;
    *) echo "unknown dataset $d" >&2; exit 1 ;;
  esac
done
echo "Done. Next: python -I data/prepare_d2.py build <DS>"
