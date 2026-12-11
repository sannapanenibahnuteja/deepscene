import pytest
from app.services.scene_advice import advise
from app.services.spatial import constraints,evaluate
from app.services.scene_generation import scene_parameters

@pytest.mark.parametrize('prompt,scene',[('a shark','a dry desert'),('a bus','a classroom'),('a ship','a highway'),('a laptop','underwater seabed'),('a polar bear','hot desert'),('a zebra','an office')])
def test_mismatches(prompt,scene):
 result=advise(prompt,scene)
 assert result['status']=='caution' and result['backgrounds'] and result['evidence']

@pytest.mark.parametrize('prompt,scene',[('a toy elephant','classroom'),('a statue of an elephant','classroom'),('an elephant figurine','classroom'),('a car','an indoor showroom'),('a fish','an aquarium in a classroom'),('a horse','the stable interior'),('no elephant','classroom')])
def test_contextual_exceptions(prompt,scene):
 assert advise(prompt,scene)['status']!='caution'

def test_representation_is_specific_to_subject():
 assert advise('a toy car next to a real elephant','classroom')['status']=='caution'

def test_explicit_screen_direction_and_not_relative():
 assert constraints('a window on the left, a sofa on the right')==[{'subject':'window','side':'left'},{'subject':'sofa','side':'right'}]
 assert constraints('a cat to the left of a dog')==[]
 assert constraints('no window on the left')==[]

def test_detection_does_not_cherry_pick():
 req=[{'subject':'window','side':'left'}]
 result=evaluate(req,[{'subject':'window','score':.8,'box':[.7,0,1,1]}, {'subject':'window','score':.13,'box':[0,0,.2,1]}])
 assert result['status']=='mismatch'
 assert evaluate(req,[])['status']=='uncertain'
 assert evaluate(req,[{'subject':'window','score':.7,'box':[0,0,.3,1]}])['status']=='passed'

def test_native_scene_quality_and_preview_tradeoff():
 assert scene_parameters({'quality':'detail','steps':28})['steps']==50
 assert scene_parameters({'quality':'detail','steps':60})['steps']==60
 assert scene_parameters({'quality':'draft','steps':20})['steps']==20
