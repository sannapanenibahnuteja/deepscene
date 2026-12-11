"""Explainable offline compatibility rules; uncertainty is never a pass."""
import re

HABITATS = {
 'elephant': ['open savanna near a waterhole', 'a forest clearing near a river'],
 'lion': ['African savanna with tall grass', 'open woodland'],
 'giraffe': ['savanna with acacia trees', 'open grassland'],
 'zebra': ['open African grassland', 'savanna near a waterhole'],
 'rhinoceros': ['open grassland', 'a spacious wildlife reserve'],
 'hippopotamus': ['a wide river with grassy banks', 'a natural wetland'],
 'tiger': ['a forest clearing', 'a wooded river bank'],
 'leopard': ['woodland', 'a rocky wildlife reserve'],
 'bear': ['a forest clearing', 'a wooded mountain valley'],
 'deer': ['a forest clearing', 'a quiet meadow'],
 'wolf': ['a forest', 'a mountain landscape'],
 'gorilla': ['a tropical forest', 'a lush forest clearing'],
 'crocodile': ['a river bank', 'a tropical wetland'],
 'whale': ['the open ocean', 'deep coastal waters'],
 'dolphin': ['the ocean near the coast', 'clear tropical sea water'],
 'shark': ['open ocean underwater', 'a coral reef underwater'],
 'octopus': ['an underwater rocky reef', 'an underwater seabed'],
 'jellyfish': ['open sea water underwater', 'coastal water underwater'],
 'fish': ['an aquarium filled with water', 'a clear pond underwater'],
 'penguin': ['a cool rocky coastline', 'a cold coastal beach'],
 'polar bear': ['Arctic sea ice', 'a snowy Arctic coastline'],
 'horse': ['an open pasture', 'a spacious paddock'],
 'cow': ['an open pasture', 'a spacious farm yard'],
 'sheep': ['a grassy pasture', 'a spacious farm yard'],
 'goat': ['a grassy hillside', 'a spacious farm yard'],
}
AQUATIC = {'whale','dolphin','shark','octopus','jellyfish','fish'}
LIVESTOCK = {'horse','cow','sheep','goat'}
INDOOR = r'\b(class\s*rooms?|kitchens?|bedrooms?|offices?|living rooms?|bathrooms?|dining rooms?|lecture halls?|rooms?|indoors?|interiors?|desks?|sofas?|couches?|cabinets?)\b'
WATER = r'\b(ocean|sea|underwater|aquarium|pond|lake|river|waterhole|pool)\b'
DRY = r'\b(desert|sand dunes?|street|road|highway|class\s*room|kitchen|office|bedroom|living room|floor|table|counter|grassland|savanna)\b'
REPRESENTATION = r'\b(toy|plush|figurine|statue|poster|painting|drawing|photo|picture|sculpture|miniature|model)\s+(?:(?:of|a|an|the|small|large|red|blue|green|wooden|ceramic|plastic|stuffed)\s+){0,5}$'
VEHICLES = {'car':'a paved street','bus':'a wide city road','truck':'a broad paved road','train':'a railway track','airplane':'an airport runway','helicopter':'an open helipad'}
BOATS = {'boat':'a calm lake','sailboat':'open coastal water','ship':'a deep-water harbour'}

def mentions(text, noun):
 text=text.lower()
 return [m for m in re.finditer(r'\b'+re.escape(noun)+r's?\b',text)
         if not re.search(r'\b(no|without|not|exclude)\s+(?:a\s+|an\s+|any\s+)?$',text[max(0,m.start()-24):m.start()])]

def real_mentions(text,noun):
 result=[]
 for match in mentions(text,noun):
  prefix=text[max(0,match.start()-90):match.start()].lower()
  suffix=text[match.end():match.end()+24].lower()
  if not re.search(REPRESENTATION,prefix) and not re.match(r'\s+(toy|figurine|statue|poster|painting|sculpture|model)\b',suffix):
   result.append(match)
 return result

def advise(prompt, description, provenance='user description'):
 text,scene=prompt.lower(),description.strip()
 lower=scene.lower()
 room,water,dry=re.search(INDOOR,lower),re.search(WATER,lower),re.search(DRY,lower)
 reasons,options,subjects=[],[],[]
 def caution(subject,reason,backgrounds):
  reasons.append(reason)
  for background in backgrounds:
   options.append({'label':background,'subject':subject,'prompt':f'A realistic photograph of {subject} in {background}, natural scale and coherent lighting'})
 for animal,habitats in HABITATS.items():
  if not real_mentions(text,animal) or (animal=='bear' and real_mentions(text,'polar bear')):continue
  subjects.append(animal)
  if animal in AQUATIC and not water and (room or dry):
   caution(animal,f'A live {animal} needs an aquatic environment. The described dry or furnished setting does not provide surrounding water; a floor or tabletop cannot support it naturally.',habitats)
  elif animal not in AQUATIC and room and not (animal in LIVESTOCK and re.search(r'\b(stable|barn)\b',lower)):
   caution(animal,f'A real {animal} is unusual in this furnished indoor space. Its habitat, life-size proportions and space needs can conflict with furniture, doorways and available clearance.',habitats)
  elif animal in {'polar bear','penguin'} and re.search(r'\b(hot desert|sand dunes|savanna)\b',lower):
   caution(animal,f'A {animal} does not naturally belong in the described hot, dry habitat; temperature, food and access to water do not fit this setting.',habitats)
  elif animal not in AQUATIC and re.search(r'\b(deep ocean|underwater seabed|coral reef underwater)\b',lower):
   caution(animal,f'A {animal} needs air and suitable support. This underwater setting does not provide its normal habitat.',habitats)
 for subject,background in {**VEHICLES,**BOATS}.items():
  if not real_mentions(text,subject):continue
  subjects.append(subject)
  exception=re.search(r'\b(garage|showroom|hangar|museum|workshop|boatyard|dry dock)\b',lower)
  if room and not exception:
   caution(subject,f'A life-size {subject} is unlikely to fit naturally in this furnished room. Check floor support, door clearance and scale; a toy or display model is different.',[background])
  elif subject in BOATS and dry and not water and not exception:
   caution(subject,f'A {subject} normally needs water for buoyancy. This dry setting would need an explicit trailer, display stand or dry dock.',[background])
 for subject in ('laptop','television','desktop computer','sofa','armchair'):
  if real_mentions(text,subject) and re.search(r'\b(underwater|ocean floor|seabed)\b',lower):
   subjects.append(subject)
   caution(subject,f'An ordinary {subject} is not designed for an underwater environment. Water, support and material behaviour make this unusual or staged.',['a dry furnished living room'])
 represented=any(mentions(text,a) and not real_mentions(text,a) for a in [*HABITATS,*VEHICLES,*BOATS])
 explanation=' '.join(reasons) or ('The requested toy, artwork or model can plausibly appear here. Check its actual size and support.' if represented else 'No known mismatch was found. This is not a realism guarantee; unfamiliar subjects, ambiguous descriptions and physical scale still need your review.')
 environment='indoor setting' if room else 'water environment' if water else 'dry outdoor or support setting' if dry else 'unconfirmed environment'
 return {'status':'caution' if reasons else 'uncertain','scene_description':scene or 'Scene not identified','provenance':provenance,'explanation':explanation,
  'evidence':f"Scene description: {scene or 'unavailable'}. Interpreted as: {environment}. Requested subjects: {', '.join(subjects) or 'not covered by these rules'}.",
  'backgrounds':options,'subjects':subjects,
  'limitations':'Local captions can omit or misidentify objects. Rules cover common animals, vehicles, aquatic settings and some household objects; they do not provide general physical or semantic understanding.'}

def caption(image,cache_dir):
 from transformers import BlipProcessor,BlipForConditionalGeneration
 from huggingface_hub import snapshot_download
 import torch
 path=snapshot_download('Salesforce/blip-image-captioning-base',cache_dir=str(cache_dir),local_files_only=True)
 torch.set_num_threads(4)
 processor=BlipProcessor.from_pretrained(path,local_files_only=True)
 model=BlipForConditionalGeneration.from_pretrained(path,local_files_only=True,use_safetensors=False).eval()
 image=image.convert('RGB');image.thumbnail((512,512))
 with torch.inference_mode():
  tokens=model.generate(**processor(images=image,return_tensors='pt'),max_new_tokens=70,num_beams=3)
 return processor.decode(tokens[0],skip_special_tokens=True)
