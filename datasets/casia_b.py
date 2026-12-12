ACQUISITIONS = {
    *(f"nm-{index:02d}" for index in range(1, 7)),
    "bg-01", "bg-02", "cl-01", "cl-02",
}
VIEWS = set(range(0, 181, 18))


def recording(subject, sequence, view):
    if not 1 <= subject <= 124 or sequence not in ACQUISITIONS or view not in VIEWS:
        raise ValueError(f"Invalid CASIA-B recording: {subject}/{sequence}/{view}")
    return f"{subject:03d}", sequence, f"{view:03d}"


def recognition_role(sequence):
    return "gallery" if sequence in ("nm-01", "nm-02", "nm-03", "nm-04") else "probe"
