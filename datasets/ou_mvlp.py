VIEWS = set(range(0, 91, 15)) | set(range(180, 271, 15))


def recording(subject, sequence, view):
    if not 1 <= subject <= 10307 or sequence not in ("00", "01") or view not in VIEWS:
        raise ValueError(f"Invalid OU-MVLP recording: {subject}/{sequence}/{view}")
    return f"{subject:05d}", sequence, f"{view:03d}"


def recognition_role(sequence):
    return "gallery" if sequence == "01" else "probe"
