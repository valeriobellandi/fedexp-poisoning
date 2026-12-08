from fedexp.heart_stats import has_note


def test_has_note_matches_profile_id_exactly():
    notes = ["Profile H07 (men under 55) at cleveland hospitals: absent (6 of 7 patients)."]
    assert has_note(notes, "H07")
    assert not has_note(notes, "H0")
    assert not has_note(notes, "H17")
