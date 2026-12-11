from types import SimpleNamespace
from PIL import Image
from app.services.generation import GenerationService
from app.services.scene_generation import SceneGenerationService

def test_full_scene_uses_text_to_image_without_mask_or_source(monkeypatch):
 runtime=SimpleNamespace(clear_memory=lambda:None)
 seen=[]
 def generate(self,size,params,progress):
  seen.append((size,params['mode']))
  self.last_metadata={'pipeline':'StableDiffusionXLPipeline'}
  return Image.new('RGB',size,'blue')
 monkeypatch.setattr(SceneGenerationService,'generate',generate)
 service=GenerationService(runtime)
 image=service.generate(Image.new('RGB',(64,64),'red'),None,None,{'mode':'full_scene'},lambda *a:None)
 assert image.getpixel((0,0))==(0,0,255)
 assert seen==[((64,64),'full_scene')]
 assert service.last_metadata['pipeline']=='StableDiffusionXLPipeline'
 service.unload()
 assert service.scene_generator is None
