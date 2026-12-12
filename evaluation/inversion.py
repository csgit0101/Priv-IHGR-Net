import torch
from torch import nn
from torch.nn import functional as F

from losses.privacy_losses import inversion_loss
from models.inversion_decoder import GEIDecoder, ResidualGEIDecoder
from utils.metrics import image_iou, ssim

from .recognition import cross_view_rank, recognition_report


def load_lpips_comparator(device, use_lpips):
    if not use_lpips:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("LPIPS is available after installing the optional lpips package.") from exc
    return lpips.LPIPS(net="alex").to(device).eval()


def fit_decoder_tensors(architecture, fit_x, fit_gei, val_x, val_gei, device, epochs, batch_size):
    """Fit an independent D0 or D1 decoder from exposed representations while the target stays frozen."""
    decoders = {"D0": GEIDecoder, "D1": ResidualGEIDecoder}
    if architecture not in decoders:
        raise ValueError(f"Unknown inversion decoder architecture: {architecture}")
    decoder = decoders[architecture](fit_x.shape[-1]).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
    best, state = float("inf"), None
    for _ in range(epochs):
        decoder.train()
        for indices in torch.randperm(len(fit_x)).split(batch_size):
            refs = fit_gei[indices].to(device)
            x = fit_x[indices].to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            inversion_loss(decoder(x), refs).backward()
            optimizer.step()
        decoder.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for x, target in zip(val_x.split(batch_size), val_gei.split(batch_size)):
                validation_loss += float(inversion_loss(decoder(x.to(device, dtype=torch.float32)), target.to(device))) * len(x)
        if validation_loss < best:
            best = validation_loss
            state = {name: tensor.detach().clone() for name, tensor in decoder.state_dict().items()}
    if state is None:
        raise ValueError("Inversion evaluation needs a positive epoch budget and usable validation observations.")
    decoder.load_state_dict(state)
    return decoder.eval()


def fit_decoder(architecture, fit, validation, device, epochs, batch_size):
    """Fit an independent D0 or D1 while the recognition checkpoint stays frozen."""
    return fit_decoder_tensors(
        architecture, fit.templates, fit.gei, validation.templates, validation.gei, device, epochs, batch_size,
    )


class GEIIdentityEncoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 2)), nn.Flatten(), nn.Linear(512, 128),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, geis):
        return self.features(geis.unsqueeze(1))


def fit_identity_encoder(clean, rows, device, epochs, batch_size):
    subjects = {value: i for i, value in enumerate(sorted({row.subject for row in rows}))}
    labels = torch.tensor([subjects[row.subject] for row in rows])
    model = GEIIdentityEncoder(len(subjects)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for indices in torch.randperm(len(rows)).split(batch_size):
            embedding = model(clean[indices].to(device))
            loss = F.cross_entropy(model.classifier(embedding), labels[indices].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


class InversionEvaluator:
    """Shared GEI pixel and clean-gallery identity recovery evaluator."""

    def __init__(self, fit_gei, fit_rows, test_gei, test_rows, device, *, epochs=20, batch_size=64, use_lpips=False):
        self.device = device
        self.batch_size = batch_size
        self.test_gei = test_gei
        self.test_rows = test_rows
        self.comparator = load_lpips_comparator(device, use_lpips)
        self.identity = fit_identity_encoder(fit_gei, fit_rows, device, epochs, batch_size)
        with torch.no_grad():
            self.clean = torch.cat([self.identity(chunk.to(device)).cpu() for chunk in test_gei.split(batch_size)])
        self.clean_summary = recognition_report(self.clean, test_rows, device, "cosine")
        self.gallery = [i for i, row in enumerate(test_rows) if row.recognition_role == "gallery"]
        self.probes = [i for i, row in enumerate(test_rows) if row.recognition_role == "probe"]

    @torch.no_grad()
    def predict(self, decoder, inputs):
        return torch.cat([decoder(chunk.to(self.device, dtype=torch.float32)).cpu() for chunk in inputs.split(self.batch_size)])

    @torch.no_grad()
    def evaluate_images(self, images, *, evaluate_identity=True):
        values = {"ssim": [], "iou": []}
        if self.comparator is not None:
            values["lpips"] = []
        for pred, target in zip(images.split(self.batch_size), self.test_gei.split(self.batch_size)):
            pred = pred.to(self.device)
            target = target.to(self.device)
            values["ssim"].append(ssim(pred, target).cpu())
            values["iou"].append(image_iou(pred, target).cpu())
            if self.comparator is not None:
                a, b = (value.unsqueeze(1).expand(-1, 3, -1, -1) * 2 - 1 for value in (pred, target))
                values["lpips"].append(self.comparator(a, b).reshape(-1).cpu())
        report = {name: float(torch.cat(score).mean()) for name, score in values.items()}
        if evaluate_identity:
            recovered = torch.cat([
                self.identity(chunk.to(self.device)).cpu() for chunk in images[self.probes].split(self.batch_size)
            ])
            report["identity"] = cross_view_rank(
                recovered, [self.test_rows[i] for i in self.probes],
                self.clean[self.gallery], [self.test_rows[i] for i in self.gallery], self.device,
            )
        return report

    @torch.no_grad()
    def evaluate_decoder(self, decoder, test_inputs, *, evaluate_identity=True):
        images = self.predict(decoder, test_inputs)
        return self.evaluate_images(images, evaluate_identity=evaluate_identity), images


def run_inversion(fit, validation, test, fit_rows, test_rows, device, *, epochs=20, batch_size=64, use_lpips=False):
    evaluator = InversionEvaluator(
        fit.gei, fit_rows, test.gei, test_rows, device, epochs=epochs, batch_size=batch_size, use_lpips=use_lpips,
    )
    summary = {"clean_gei": evaluator.clean_summary}
    # Table 8 and Fig. 6: training-mean GEI is a constant pixel reference only (no identity recovery).
    mean_images = fit.gei.mean(dim=0, keepdim=True).expand_as(test.gei).clone()
    summary["training_mean"] = evaluator.evaluate_images(mean_images, evaluate_identity=False)
    examples = {"training_mean": mean_images}
    # The auxiliary training decoder is intentionally excluded from this audit.
    for architecture in ("D0", "D1"):
        decoder = fit_decoder(architecture, fit, validation, device, epochs, batch_size)
        summary[architecture], examples[architecture] = evaluator.evaluate_decoder(
            decoder, test.templates, evaluate_identity=True,
        )
    return summary, examples
