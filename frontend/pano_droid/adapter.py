"""Build the spherical sliding-window frontend."""

from .interfaces import PanoDROIDFrontend


def build_frontend_from_config(config: dict) -> PanoDROIDFrontend:
    from frontend.spherical_selfi.runtime import build_spherical_selfi_frontend_from_config

    if config["Frontend"]["mode"] != "spherical_selfi_window":
        raise ValueError("This release supports the spherical_selfi_window frontend.")
    return build_spherical_selfi_frontend_from_config(config)
