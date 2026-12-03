"""
Modul pra-pemrosesan teks dan pelabelan lexicon-based (SEMMA — Tahap Modify).
Dirancang 100% idempotent dan dibagikan antara Notebook, Training Pipeline, dan Streamlit Inference
agar hasil pra-pemrosesan antara pelatihan dan prediksi teks baru dijamin identik.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

LABELS = ["negatif", "netral", "positif"]

# Kata sentimen domain aplikasi investasi / sekuritas (Stockbit)
DOMAIN_LEXICON: Dict[str, int] = {
    # Positif
    "bagus": 4, "mantap": 5, "mudah": 3, "membantu": 4, "lengkap": 3, "keren": 4, "terbaik": 5,
    "good": 4, "nice": 4, "best": 5, "great": 4, "oke": 2, "cepat": 3, "puas": 4, "suka": 3,
    "rekomendasi": 4, "recommended": 4, "merekomendasikan": 4, "rekomen": 4,
    "friendly": 3, "simpel": 3, "simple": 3, "praktis": 3, "lancar": 3,
    "informatif": 4, "terpercaya": 4, "dipercaya": 4, "percaya": 3, "aman": 3,
    "top": 4, "mantul": 5, "sip": 3, "berguna": 4, "bermanfaat": 4,
    "memudahkan": 4, "mempermudah": 4, "terimakasih": 3, "paham": 2, "mengerti": 2,
    "nyaman": 3, "jelas": 2, "akurat": 3, "canggih": 3, "edukatif": 3, "worth": 3, "love": 4,
    "enak": 3, "cocok": 3, "gampang": 3, "ramah": 3, "baik": 3, "selesai": 2, "solusi": 2,
    "easy": 3, "fast": 3, "cuan": 3, "stunning": 4, "like": 3, "responsif": 3, "amazing": 4,
    "bantuan": 2, "terbantu": 3, "kompatibel": 2, "terlengkap": 4, "gas": 2, "lumayan": 2,
    "layak": 3, "luarbiasa": 5, "respect": 4, "cakep": 4, "satset": 4, "jempol": 4,
    "terkeren": 4, "termudah": 4, "memuaskan": 4, "stabil": 3, "hebat": 4, "sempurna": 5,
    "berkelas": 4, "terhibur": 3, "pertahankan": 2, "sukses": 3, "profit": 3, "untung": 2,
    "amanah": 4,
    # Negatif
    "error": -4, "eror": -4, "lambat": -3, "lemot": -4, "lama": -2, "lag": -3, "ngelag": -3,
    "crash": -4, "bug": -3, "gagal": -4, "susah": -3, "sulit": -3, "ribet": -3, "kecewa": -4,
    "mengecewakan": -4, "buruk": -4, "jelek": -4, "parah": -4, "rugi": -3, "payah": -4,
    "hang": -4, "down": -3, "gangguan": -3, "delay": -3, "pending": -3, "tertunda": -3,
    "hilang": -2, "mahal": -2, "bad": -4, "worst": -5, "nyangkut": -3, "keluar": -1,
    "maaf": 0, "kurang": -2, "masalah": -3, "bermasalah": -3, "penipuan": -5, "tipu": -5,
    "tolong": -1, "menunggu": -2, "tunggu": -1, "reject": -3, "ketinggalan": -3,
    "kenapa": -1, "malah": -2, "lupa": -1, "kocak": -2, "mending": -3, "terlalu": -2,
    "menyusahkan": -4, "asu": -4, "freeze": -3, "ngefreeze": -3, "uninstall": -3, "maintenance": -1,
    "sayangnya": -2, "abal": -4, "reconnecting": -4, "reconnect": -4, "loading": -2,
    "stuck": -3, "sial": -4, "bangke": -5, "taik": -5, "sampah": -4, "kekurangan": -2,
    "keluhan": -2, "mengeluhkan": -3, "hambatan": -3, "kendala": -3, "kacau": -4,
    "bobrok": -5, "busuk": -5, "aneh": -2, "burik": -3, "aduh": -2, "ruginya": -3,
}

# Kata domain saham/finansial & kata umum InSet yang netral dalam konteks ulasan aplikasi
NEUTRAL_DOMAIN = {
    "saham", "aplikasi", "hari", "jam", "masuk", "beli", "jual", "harga", "pasar",
    "market", "dana", "investasi", "sekuritas", "bank", "order", "fitur", "pemula", "baru",
    # Kata penguat & kerja umum
    "sangat", "banget", "sekali", "paling", "sering", "sudah", "tarik",
    "balas", "update", "terbaru", "cs", "kadang", "pakai", "guna", "lebih",
    # Kata non-sentimen yang berbobot bias di InSet (termasuk hasil audit Opsi A)
    "mau", "buat", "lain", "data", "tampilan", "pas", "daftar", "transaksi", "kayak",
    "makin", "pagi", "proses", "aku", "mulu", "coba", "jago", "saldo", "chat", "kerja",
    "pengguna", "biar", "semakin", "open", "saran", "tambah", "sistem", "broker", "meminta",
    "satu", "informasi", "tau", "sebelah", "memang", "lihat", "para", "kata", "live",
    "portofolio", "mulai", "pindah", "bulan", "juta", "butuh", "tanggal", "pihak", "soal",
    "membuat", "menurut", "jawab", "begini", "info", "suruh", "disuruh", "penggunaan",
    "gara", "nasabah", "hapus", "kena", "tim", "foto", "gua", "terutama", "menambah",
    "beda", "isi", "real", "usah", "pengalaman", "hasil", "lewat", "dunia", "lot",
    "jawaban", "pendaftaran", "naik", "besar", "cari", "kirim", "balik", "pelayanan",
    "support", "layanan", "perbaikan", "belajar", "pilihan", "kasih", "sedikit", "seperti",
    "cukup", "pasti", "akun", "sama", "ya", "harus", "kalau", "bintang", "semoga", "kode",
    "bagaimana", "malam", "siang", "sore", "minggu", "seminggu", "kemarin", "bergabung",
    "semua", "turun", "mewujudkan", "nya", "dengan", "sekarang",
    # Tambahan Opsi A — menghilangkan bobot kebalik/noise InSet
    "benar", "gabung", "jauh", "biasa", "apa", "cuma", "cuman", "jadi", "atas", "sendiri",
    "tetap", "punya", "langsung", "terjadi", "giliran", "tempat", "tua", "ikut", "ambil",
    "gambar", "dikasih", "dikira", "melihat", "otomatis", "menyediakan", "asli", "modal",
    "receh", "tinggi", "setengah", "luas", "meskipun", "seandainya", "sengaja", "penjelasan",
    "jaga", "kelas", "tutup", "akses", "detail", "mungkin", "soalnya", "tinggal", "kebanyakan",
    "dikit", "perlu", "gila", "menarik", "terima", "buka", "uang", "duit", "simpan", "bertumbuh",
    "bertanya", "rumah", "dirimu", "belanja",
    "saya", "ini", "itu", "yang", "dan", "di", "ke", "dari", "untuk", "pada", "adalah",
}

NEGATIONS = {"tidak", "bukan", "belum", "tanpa", "kurang"}
PROHIBITIONS = {"jangan"}
INTERJECTIONS = {"aduh", "wah", "duh", "astaga", "waduh"}
NEG_TARGETS = {
    "bisa", "ada", "masuk", "muncul", "jalan", "berfungsi", "respon", "balas",
    "cair", "terima", "diterima", "update", "sesuai", "jelas", "dibalas", "diproses",
    "approve", "diapprove", "dapat", "load", "verifikasi", "diverifikasi", "terverifikasi",
    "proses", "buka", "dibuka", "login",
}
NO_BAD_TARGETS = {"masalah", "bug", "error", "kendala", "hambatan", "gangguan", "iklan", "lag", "ngelag", "keluhan"}
CONTRAST = {"tapi", "tetapi", "namun", "padahal", "sayangnya", "cuman", "cuma", "hanya"}
CONTRAST_W = 2
CONTRAST_SPAN = 6
NEG_WINDOW = 3

# Kamus normalisasi kata gaul & domain Stockbit (menggabungkan semua patch jadi satu dict bersih)
SLANG_OVERRIDES: Dict[str, str] = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "ngak": "tidak", "nga": "tidak", "ngk": "tidak",
    "nggk": "tidak", "gx": "tidak", "ndak": "tidak", "kaga": "tidak", "kagak": "tidak",
    "tdk": "tidak", "g": "tidak", "gag": "tidak",
    "gabisa": "tidak bisa", "gajelas": "tidak jelas", "gada": "tidak ada", "gaada": "tidak ada",
    "gausah": "tidak usah",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget", "yg": "yang", "yng": "yang",
    "klu": "kalau", "kalo": "kalau", "klo": "kalau", "kl": "kalau",
    "apk": "aplikasi", "app": "aplikasi", "apps": "aplikasi", "aplikasinya": "aplikasi",
    "apl": "aplikasi", "saplikkasi": "aplikasi",
    "udh": "sudah", "udah": "sudah", "dah": "sudah", "dh": "sudah", "ydah": "sudah",
    "blm": "belum", "belom": "belum", "blom": "belum",
    "eror": "error", "erorr": "error", "errorr": "error", "lemott": "lemot", "lelet": "lemot",
    "ngefreze": "freeze", "ngefreeze": "freeze", "ngebug": "bug",
    "mantab": "mantap", "mantep": "mantap", "mantul": "mantap", "mantaps": "mantap",
    "manteup": "mantap", "jos": "mantap", "joss": "mantap", "joos": "mantap",
    "jossjisss": "mantap", "jossjis": "mantap", "josjis": "mantap",
    "ok": "oke", "okee": "oke", "okey": "oke", "okay": "oke",
    "bgs": "bagus", "bgus": "bagus",
    "mksh": "terimakasih", "makasih": "terimakasih", "thanks": "terimakasih",
    "tq": "terimakasih", "trims": "terimakasih", "trimakasih": "terimakasih",
    "terimakasi": "terimakasih",
    "dipahami": "paham", "dimengerti": "mengerti", "pahami": "paham",
    "digunakan": "guna", "gunakan": "guna", "sy": "saya", "aja": "saja",
    "good": "good", "nice": "nice", "best": "best", "god": "good", "gud": "good",
    "narik": "tarik", "bca": "bca", "gokil": "keren", "sayangnya": "sayangnya",
    "week": "minggu", "masukin": "masukkan", "to": "to", "so": "so", "in": "in",
    "or": "or", "m": "m", "it": "it",
    "riject": "reject", "direject": "reject", "dpet": "dapat", "wd": "withdraw",
    "membatu": "membantu", "membntu": "membantu", "mambantu": "membantu",
    "gass": "gas", "gasss": "gas", "sladonya": "saldo",
    "toop": "top", "keran": "keren", "juge": "juga", "acun": "akun",
    "verivikasi": "verifikasi", "tlg": "tolong", "skrg": "sekarang", "lgsung": "langsung",
    "sperti": "seperti", "unttuk": "untuk", "berimvestasi": "investasi",
    "securitas": "sekuritas", "scuritas": "sekuritas", "bingbngan": "bimbingan",
}

PHRASE_REPLACEMENTS: List[Tuple[str, str]] = [
    ("terima kasih", "terimakasih"),
    ("luar biasa", "luarbiasa"),
    ("force close", "crash"),
    ("force stop", "crash"),
    ("dua jempol", "jempol"),
    ("bintang lima", "bagus"),
    ("bintang satu", "buruk"),
    ("bintang 1", "buruk"),
    ("bintang 5", "bagus"),
    ("user friendly", "friendly"),
]

# Kata yang tidak boleh di-stem karena merubah makna (misal menarik -> tarik, lemot -> lot)
NO_STEM_WORDS = set(DOMAIN_LEXICON.keys()) | {"menarik", "tertarik", "penarikan", "pemula", "aplikasi"}


class SentimentPreprocessor:
    """Pipeline pra-pemrosesan + leksikon yang bersih, idempotent, dan deterministik."""

    def __init__(
        self,
        lexicon_dir: str | Path = "lexicon",
        stem_cache_path: Optional[str | Path] = None,
        use_stemmer: bool = True,
    ):
        self.lexicon_dir = Path(lexicon_dir)
        self.stem_cache_path = Path(stem_cache_path) if stem_cache_path else (self.lexicon_dir / "stem_cache.json")

        self.sastrawi_stop = set(StopWordRemoverFactory().get_stop_words())
        self.lexicon: Dict[str, int] = {}
        self.lex_stats: Dict[str, int] = {}
        self.slang: Dict[str, str] = {}
        self.slang_values: set[str] = set()
        self._fuzzy_cache: Dict[str, str] = {}
        self._fuzzy_targets: List[str] = sorted({
            "bagus", "mantap", "mudah", "membantu", "lengkap", "keren", "terbaik",
            "rekomendasi", "recommended", "friendly", "simpel", "praktis", "lancar",
            "informatif", "terpercaya", "berguna", "bermanfaat", "memudahkan", "mempermudah",
            "terimakasih", "mengerti", "nyaman", "akurat", "canggih", "edukatif",
            "error", "lambat", "lemot", "ngelag", "crash", "gagal", "susah", "sulit",
            "ribet", "kecewa", "mengecewakan", "buruk", "jelek", "parah", "payah",
            "gangguan", "delay", "pending", "tertunda", "nyangkut", "masalah",
            "bermasalah", "penipuan", "aplikasi", "verifikasi",
        })

        self._load_lexicon()
        self._load_slang()

        # Stopword untuk tahap fitur TF-IDF: JANGAN hapus kata negasi, kontras, penguat, atau kata sentimen!
        self.keep_words = (
            NEGATIONS
            | PROHIBITIONS
            | CONTRAST
            | set(DOMAIN_LEXICON.keys())
            | {"sangat", "banget", "lebih", "paling", "terlalu", "bisa", "ada", "oke", "tolong", "kenapa"}
        )
        extra_stops = {
            "nya", "sih", "dong", "deh", "lah", "kok", "nih", "ya", "yaa", "min",
            "stockbit", "aplikasi", "saya", "aku", "gue", "kak", "mas", "bos",
        }
        self.stopwords = (self.sastrawi_stop | extra_stops) - self.keep_words

        self._stemmer = StemmerFactory().create_stemmer() if use_stemmer else None
        self._stem_cache: Dict[str, str] = {}
        if self.stem_cache_path.exists():
            try:
                self._stem_cache = json.loads(self.stem_cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._stem_cache = {}

    def _load_lexicon(self) -> None:
        pos = pd.read_csv(self.lexicon_dir / "inset_positive.tsv", sep="\t")
        neg = pd.read_csv(self.lexicon_dir / "inset_negative.tsv", sep="\t")

        lex: Dict[str, int] = {}
        for d in (pos, neg):
            for w, s in zip(d["word"].astype(str).str.lower().str.strip(), d["weight"]):
                lex[w] = lex.get(w, 0) + int(s)

        both = set(pos["word"].astype(str).str.lower().str.strip()) & set(
            neg["word"].astype(str).str.lower().str.strip()
        )
        n_before_override = len(lex)

        changed = {w: (lex.get(w, None), s) for w, s in DOMAIN_LEXICON.items() if lex.get(w) != s}
        lex.update(DOMAIN_LEXICON)

        # Hapus stopword Sastrawi dari leksikon kecuali kata sentimen yang memang dikurasi
        keep_lex = set(DOMAIN_LEXICON.keys())
        removed_stop = [w for w in list(lex) if w in self.sastrawi_stop and w not in keep_lex]
        for w in removed_stop:
            lex.pop(w, None)

        # Hapus kata negasi/larangan (kecuali "kurang" yang punya bobot sendiri bila berdiri sendiri)
        for w in (NEGATIONS - {"kurang"}) | PROHIBITIONS:
            lex.pop(w, None)

        # Hapus kata domain netral & kata target negasi
        removed_neutral = 0
        for w in (NEUTRAL_DOMAIN | NEG_TARGETS):
            if w not in DOMAIN_LEXICON and w in lex:
                lex.pop(w, None)
                removed_neutral += 1

        # Hapus entri bernilai 0 agar kamus ringkas
        self.lexicon = {w: s for w, s in lex.items() if s != 0}
        self.lex_stats = {
            "inset_pos": len(pos),
            "inset_neg": len(neg),
            "inset_overlap": len(both),
            "inset_unique": n_before_override,
            "domain_overrides": len(changed),
            "stopwords_removed": len(removed_stop),
            "neutral_removed": removed_neutral,
            "final_size": len(self.lexicon),
        }

    def _load_slang(self) -> None:
        slang_df = pd.read_csv(self.lexicon_dir / "slang.csv")
        self.slang = dict(
            zip(
                slang_df["slang"].astype(str).str.lower().str.strip(),
                slang_df["formal"].astype(str).str.lower().str.strip(),
            )
        )
        self.slang.update(SLANG_OVERRIDES)
        self.slang_values = set(self.slang.values())

    @staticmethod
    def clean_text(text: str) -> str:
        t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
        t = t.lower()
        t = re.sub(r"http\S+|www\.\S+", " ", t)
        t = re.sub(r"@\w+|#\w+", " ", t)
        t = re.sub(r"\b([a-z]+)2(nya)?\b", r"\1 \1", t)
        t = re.sub(r"[^a-z\s]", " ", t)
        t = re.sub(r"(.)\1{2,}", r"\1", t)
        return re.sub(r"\s+", " ", t).strip()

    def _norm_once(self, w: str) -> str:
        if w in self.slang:
            return self.slang[w]
        if w.endswith("nya") and len(w) > 5:
            base = w[:-3]
            if base in self.lexicon or base in self.slang_values or base in self.slang:
                return self.slang.get(base, base)
        return w

    def _fuzzy_fix(self, w: str) -> str:
        if (
            len(w) < 5
            or w in self.lexicon
            or w in self.slang
            or w in self.slang_values
            or w in self.sastrawi_stop
            or w in NEUTRAL_DOMAIN
            or w in NEG_TARGETS
            or w in CONTRAST
        ):
            return w
        if w not in self._fuzzy_cache:
            m = difflib.get_close_matches(w, self._fuzzy_targets, n=1, cutoff=0.85)
            self._fuzzy_cache[w] = m[0] if m else w
        return self._fuzzy_cache[w]

    def normalize_token(self, w: str) -> str:
        out = self._norm_once(w)
        if out != w and " " not in out and out in self.slang and self.slang[out] != out:
            out = self._norm_once(out)
        if " " not in out:
            out = self._fuzzy_fix(out)
        return out

    def normalize_text(self, clean: str) -> str:
        out = " ".join(self.normalize_token(w) for w in clean.split())
        out = re.sub(r"\s+", " ", out).strip()
        for src, dst in PHRASE_REPLACEMENTS:
            out = re.sub(rf"\b{re.escape(src)}\b", dst, out)
        return re.sub(r"\s+", " ", out).strip()

    def _negate(self, window: List[str], mult: int) -> Optional[Tuple[int, int, str]]:
        for k, t in enumerate(window):
            if t in INTERJECTIONS:
                return None
            if t in NEG_TARGETS:
                nxt = window[k + 1] if k + 1 < len(window) else None
                nxt2 = window[k + 2] if k + 2 < len(window) else None
                if t == "ada":
                    # "tidak ada masalah / bug / kendala / iklan" -> positif
                    if nxt and (nxt in NO_BAD_TARGETS or self.lexicon.get(nxt, 0) < 0):
                        val = -self.lexicon.get(nxt, -3)
                        return val * mult, k + 2, f"{t} {nxt}"
                    if nxt2 and (nxt2 in NO_BAD_TARGETS or self.lexicon.get(nxt2, 0) < 0):
                        val = -self.lexicon.get(nxt2, -3)
                        return val * mult, k + 3, f"{t} {nxt} {nxt2}"
                return -3 * mult, k + 1, t
            if self.lexicon.get(t, 0) != 0:
                return -self.lexicon[t] * mult, k + 1, t
        return None

    def score_tokens(self, tokens: List[str], explain: bool = False):
        score, n_match, hits = 0, 0, []
        i = 0
        mult = 1
        contrast_rem = 0

        while i < len(tokens):
            w = tokens[i]
            if contrast_rem > 0:
                contrast_rem -= 1
                if contrast_rem == 0:
                    mult = 1

            window = tokens[i + 1 : i + 1 + NEG_WINDOW]

            if w in CONTRAST:
                # Hanya aktifkan bobot kontras 2x jika memang ada sentimen sebelumnya atau kata "sayangnya"
                if n_match > 0 or w == "sayangnya":
                    mult = CONTRAST_W
                    contrast_rem = CONTRAST_SPAN
                if self.lexicon.get(w, 0):
                    s = self.lexicon[w]
                    score += s
                    n_match += 1
                    hits.append(f"{w}({s:+})")
            elif w in PROHIBITIONS:
                # "jangan" hanya membalik kata positif ("jangan percaya"), tidak membalik makian negatif!
                pos_k = next((k for k, t in enumerate(window) if self.lexicon.get(t, 0) > 0), None)
                if pos_k is not None:
                    t = window[pos_k]
                    s = -self.lexicon[t] * mult
                    score += s
                    n_match += 1
                    hits.append(f"{w} {t}({s:+})")
                    i += pos_k + 1
            elif w in NEGATIONS:
                r = self._negate(window, mult)
                if r:
                    s, skip, what = r
                    score += s
                    n_match += 1
                    hits.append(f"{w} {what}({s:+})")
                    i += skip
                elif self.lexicon.get(w, 0):
                    s = self.lexicon[w] * mult
                    score += s
                    n_match += 1
                    hits.append(f"{w}({s:+})")
            elif w == "suka" and any(self.lexicon.get(t, 0) < 0 for t in window[:2]):
                pass  # "suka error / suka ngelag" -> suka bermakna sering
            elif self.lexicon.get(w, 0):
                s = self.lexicon[w] * mult
                score += s
                n_match += 1
                hits.append(f"{w}({s:+})")
            i += 1

        return (score, n_match, hits) if explain else (score, n_match)

    @staticmethod
    def label_from_score(score: int) -> str:
        if score > 0:
            return "positif"
        if score < 0:
            return "negatif"
        return "netral"

    def stem_word(self, w: str) -> str:
        if w in self._stem_cache:
            return self._stem_cache[w]
        if self._stemmer is None:
            return w
        s = self._stemmer.stem(w)
        self._stem_cache[w] = s
        return s

    def stem_word_safe(self, w: str) -> str:
        if w in NO_STEM_WORDS:
            return w
        s = self.stem_word(w)
        if s == w:
            return s
        if self.lexicon.get(w, 0) * self.lexicon.get(s, 0) < 0:
            return w
        return s

    def to_model_text(self, tokens: List[str], stemmed: bool = True) -> str:
        kept = [t for t in tokens if t not in self.stopwords and len(t) > 1]
        if not stemmed:
            return " ".join(kept)
        return " ".join(self.stem_word_safe(t) for t in kept)

    def preprocess_single(self, raw_text: str) -> Dict[str, object]:
        """Proses 1 ulasan mentah secara lengkap untuk inference & explainability."""
        clean = self.clean_text(raw_text)
        norm = self.normalize_text(clean)
        tokens = norm.split()
        lex_score, n_match, hits = self.score_tokens(tokens, explain=True)
        lex_label = self.label_from_score(lex_score)
        text_nostem = self.to_model_text(tokens, stemmed=False)
        text_stem = self.to_model_text(tokens, stemmed=True)
        return {
            "raw": raw_text,
            "clean": clean,
            "normalized": norm,
            "tokens": tokens,
            "text_nostem": text_nostem,
            "text_stem": text_stem,
            "lex_score": lex_score,
            "lex_n_match": n_match,
            "lex_hits": hits,
            "lex_label": lex_label,
        }

    def save_stem_cache(self, path: Optional[str | Path] = None) -> None:
        target = Path(path) if path else self.stem_cache_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self._stem_cache, ensure_ascii=False), encoding="utf-8")
