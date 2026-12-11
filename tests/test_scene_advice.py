from app.services.scene_advice import advise

def test_elephant_classroom():
 r=advise("add an elephant", "A classroom with desks and chairs")
 assert r["status"]=="caution" and len(r["backgrounds"])==2
 assert "space" in r["explanation"]

def test_toy_is_not_treated_as_real_animal():
 assert advise("a toy elephant", "classroom")["status"]!="caution"

def test_unknown_is_not_certified_realistic():
 r=advise("add a spaceship", "unknown")
 assert r["status"]=="uncertain" and "not a realism guarantee" in r["explanation"]

def test_aquatic_reason_and_word_boundaries():
 assert "aquatic" in advise("whale", "office")["explanation"]
 assert not advise("a million books", "classroom")["backgrounds"]

def test_matching_habitat_not_warned():
 assert advise("elephant", "savanna")["status"]!="caution"
