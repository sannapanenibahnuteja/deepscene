"""One-shot captioning in the existing local worker container, without queueing."""
import base64,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app.core.config import get_settings
from app.services.scene_advice import advise,caption
if __name__ == "__main__":
 try:
  data=json.load(sys.stdin)
  if len(data.get("image",""))>4_000_000: raise ValueError("Preview too large")
  with Image.open(io.BytesIO(base64.b64decode(data["image"],validate=True))) as image:
   if image.width*image.height>1_000_000:raise ValueError("Preview too large")
   description=caption(image,get_settings().model_cache_dir)
  result=advise(data["prompt"],description,"local BLIP image caption (estimated)")
 except Exception:
  result={"error":"Scene captioning is unavailable. Run scripts/setup_context_studio.ps1 to restore the local caption model, or describe the scene yourself. No image was sent online."}
 print(json.dumps(result))
