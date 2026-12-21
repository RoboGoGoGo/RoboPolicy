from robopolicy.contact_boundary import ContactBoundary


def test_replan_after_observing_a_settled_grasp():
    gate = ContactBoundary()
    gate.start(.08)
    widths = [.08, .08, .06, .04, .03, .027, .025, .025, .025]
    triggered = [gate.observe(i, width, close=(i >= 3)) for i, width in enumerate(widths, 1)]
    assert triggered == [False] * 7 + [True, True]


def test_already_open_and_command_chatter_do_not_interrupt():
    gate = ContactBoundary()
    gate.start(.08)
    for i in range(1, 16):
        assert not gate.observe(i, .079, False)
    gate.start(.08)
    for i in range(1, 16):
        assert not gate.observe(i, .030, bool(i % 2))
