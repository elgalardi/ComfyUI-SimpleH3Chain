"""First/last frame routing for Simple H3 scene chains."""


class SimpleH3FrameGate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("H3_CHAIN_STATE",),
                "image": ("IMAGE",),
            },
            "optional": {"last_frame": ("IMAGE",)},
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING", "IMAGE")
    RETURN_NAMES = ("first_frame", "is_first_scene", "status", "last_frame")
    FUNCTION = "select"
    CATEGORY = "MiniMax H3/Simple Chain"
    DESCRIPTION = (
        "Pass the original opening image only on scene 1 of a new chain (not when it continues a clip of "
        "the Clip Bin or another video: then the previous clip's frames open the scene). "
        "The optional last frame passes through on every scene. "
        "No resizing, copying or image processing is performed."
    )

    def select(self, state, image, last_frame=None):
        scene = int(state["index"])
        # Continuing a previous clip (Clip Bin / existing video): its frames open the scene, not the picture.
        first = scene == 1 and not state.get("external_context")
        status = (
            f"Scene {scene}: first frame {'connected' if first else 'omitted'}"
            f"{' (continuing a previous clip)' if scene == 1 and not first else ''}; "
            f"last frame {'connected' if last_frame is not None else 'omitted'}"
        )
        return image if first else None, first, status, last_frame
