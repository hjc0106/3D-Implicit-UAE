"""Shared, offline resources for the native OneWorld entry points."""

from uni3d import paths


def local_lpips():
    paths.add("3drae")
    from disc.lpips import LPIPS
    weights = paths.REPO_ROOTS["3drae"] / "checkpoints/perceptual"
    return LPIPS(weights / "vgg16-397923af.pth", weights / "vgg.pth")


def wrap_decoder(model, kwargs):
    """Keep Pi3 point projections in FP32 across the FSDP boundary."""
    from oneworld.rae.checkpoint import wrap_rae_mdf_decoder_fsdp
    wrapped, params = wrap_rae_mdf_decoder_fsdp(model, kwargs)

    # The upstream point head is itself an FSDP root, so its BF16 outputs
    # escape into decode_pi3_centres' autocast-disabled FP32 camera einsum.
    def point_coordinates(module, args, output):
        return tuple(t.float() for t in output)

    model.encoder.pi3x.point_head.register_forward_hook(point_coordinates)
    return wrapped, params
