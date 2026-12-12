"""Record the evolving map immediately before a new window enters the backend."""
from pathlib import Path
import torch

def enable_capture(backend, folder):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    process, finalize = backend.process_packet, backend.finalize
    state = {"last": None, "index": 0}

    @torch.no_grad()
    def write():
        if state["last"] is None:
            return
        m = backend.map
        poses = backend._canonical_frame_global_poses(set(backend.frame_pose_owner_node))
        if not poses or not m.get_xyz.numel():
            return
        data = {name: getattr(m, "get_" + name).detach().cpu()
                for name in ("xyz", "scaling", "rotation", "opacity", "features")}
        data.update(frame_ids=list(poses), c2w=torch.stack(list(poses.values())).cpu(), frame=state["last"])
        torch.save(data, root / f"{state['index']:05d}.pt")
        state["index"] += 1

    def process_window(packet):
        write()
        result = process(packet)
        state["last"] = max(int(x) for x in packet.frame_ids)
        return result

    def finish():
        result = finalize()
        write()
        return result

    backend.process_packet = process_window
    backend.finalize = finish
