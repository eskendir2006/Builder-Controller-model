import numpy as np

from codesign.morph import (BEAM_MOTOR, BEAM_WELD, N_MAX, SPRING_STIFF, WHEEL, Design,
                            random_design)
from codesign.sim import LIMB_RANGE, OBS_DIM, Sim, SimConfig


def car(scale=1):
    return Design().add(0, 4, WHEEL, scale).add(0, 5, WHEEL, scale)


def run(sim, policy, steps=None):
    total = 0.0
    while not sim.done and (steps is None or sim.t < steps):
        reward, _ = sim.step(policy(sim))
        total += reward
    return total


def const(value):
    return lambda sim: np.full(N_MAX, value, dtype=np.float32)


def test_obs_shape_and_padding():
    sim = Sim(car(), "push", seed=0)
    obs = sim.obs()
    assert obs.shape == (N_MAX, OBS_DIM) and obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert not obs[3:].any()


def test_robot_settles_at_rest_with_zero_action():
    sim = Sim(car(), "locomote", seed=1)
    x0 = sim.chassis.position.x
    run(sim, const(0.0), steps=100)
    assert not sim.exploded
    assert abs(sim.chassis.position.x - x0) < 0.05
    assert abs(sim.chassis.velocity.y) < 0.05
    sim.obs()
    assert sim.contact[1] == 1.0 and sim.contact[2] == 1.0 and sim.contact[0] == 0.0


def test_positive_command_spins_wheel_positive():
    sim = Sim(Design().add(0, 2, WHEEL, 0), "locomote", seed=0)  # wheel on top, in the air
    run(sim, const(1.0), steps=20)
    assert sim.joint_speed(1) > 5.0


def test_driving_makes_progress_and_brute_force_overshoots():
    # Clockwise wheels (negative command) drive towards +x.
    sim = Sim(car(), "locomote", seed=2)
    ret = run(sim, const(-1.0))
    assert sim.chassis.position.x > 5.0
    assert ret > 0
    assert not sim.exploded

    back = Sim(car(), "locomote", seed=2)
    run(back, const(1.0))
    assert back.score < 0 and not back.success


def test_stopping_in_the_zone_succeeds():
    sim = Sim(car(), "locomote", seed=3)

    def policy(s):
        err = s.goal_x - s.chassis.position.x
        return np.full(N_MAX, -np.clip(err, -1, 1), dtype=np.float32)

    run(sim, policy)
    assert sim.success and 150 < sim.score <= 200
    assert sim.t < sim.cfg.max_steps


def test_push_task_moves_block_to_zone():
    sim = Sim(car(), "push", seed=4)

    def policy(s):
        err = s.goal_x - s.block.position.x
        return np.full(N_MAX, -np.clip(1.5 * err, -1, 1), dtype=np.float32)

    ret = run(sim, policy)
    assert sim.block.position.x > 4.0
    assert sim.score > 50 and ret > 5


def test_motor_limb_tracks_target_angle():
    d = Design().add(0, 2, BEAM_MOTOR, 0)  # limb pointing up from the top slot
    sim = Sim(d, "locomote", seed=0, cfg=SimConfig(perturb=0.0))
    run(sim, const(0.5), steps=80)
    assert abs(sim.joint_angle(1) - 0.5 * LIMB_RANGE) < 0.1
    run(sim, const(-0.5), steps=160)
    assert abs(sim.joint_angle(1) + 0.5 * LIMB_RANGE) < 0.1


def test_spring_returns_to_rest_and_weld_shares_body():
    d = Design().add(0, 2, BEAM_WELD, 0).add(1, 1, SPRING_STIFF, 0)
    sim = Sim(d, "locomote", seed=0, cfg=SimConfig(perturb=0.0))
    assert sim.group == [0, 0, 2] and set(sim.bodies) == {0, 2}
    sim.bodies[2].angular_velocity = 6.0
    run(sim, const(0.0), steps=5)
    assert abs(sim.joint_angle(2)) > 0.02
    run(sim, const(0.0), steps=200)
    assert abs(sim.joint_angle(2)) < 0.08 and not sim.exploded


def test_same_seed_is_deterministic_and_seeds_differ():
    def final(seed):
        sim = Sim(car(), "push", seed=seed)
        run(sim, const(-0.6))
        return sim.score, sim.goal_x

    assert final(7) == final(7)
    assert final(7)[1] != final(8)[1]


def test_random_designs_do_not_explode_under_random_actions():
    rng = np.random.default_rng(0)
    exploded = 0
    for k in range(40):
        sim = Sim(random_design(rng), "push" if k % 2 else "locomote", seed=k,
                  cfg=SimConfig(max_steps=150))
        while not sim.done:
            sim.step(rng.uniform(-1, 1, N_MAX))
            assert np.isfinite(sim.obs()).all()
        exploded += sim.exploded
    assert exploded == 0


def test_terrain_profiles():
    from codesign.terrain import NO_CEILING, PIT_FLOOR, make_terrain
    flat = lambda scale: 1.0  # noqa: E731
    gap = make_terrain("gap", flat)
    assert gap.ground_at(0.0) == 0.0 and gap.ground_at(4.5) == PIT_FLOOR
    assert gap.ground_at(5.2) == 0.0
    tunnel = make_terrain("tunnel", flat)
    assert tunnel.ceiling_at(4.0) < 1.0 and tunnel.ceiling_at(0.0) == NO_CEILING
    stairs = make_terrain("stairs", flat)
    assert 0 < stairs.ground_at(3.6) < stairs.ground_at(5.0) < stairs.ground_at(9.0)
    course = make_terrain("course", flat)
    assert course.ground_at(3.0) == PIT_FLOOR and course.ceiling_at(6.0) < 1.0


def test_scan_sees_terrain_ahead():
    from codesign.sim import _G_SCAN, DYN_DIM, SCAN
    sim = Sim(car(), "tunnel", seed=0, cfg=SimConfig(perturb=0.0))
    g = sim.obs()[0, DYN_DIM + sim.static.shape[1]:]
    assert (g[_G_SCAN:_G_SCAN + len(SCAN)] == 0).all()  # flat floor everywhere
    ceiling = g[_G_SCAN + len(SCAN):_G_SCAN + 2 * len(SCAN)]
    assert (ceiling[:-1] == 1).all() and ceiling[-1] < 0.3  # tunnel starts 3 m ahead
    gap = Sim(car(), "gap", seed=0, cfg=SimConfig(perturb=0.0))
    sim_x = gap.chassis.position.x
    gap.chassis.position = (sim_x + 2.0, gap.chassis.position.y)  # gap now ~2 m ahead
    g = gap.obs()[0, DYN_DIM + gap.static.shape[1]:]
    assert g[_G_SCAN:_G_SCAN + len(SCAN)].min() < 0


def test_course_needs_more_than_a_simple_car():
    from codesign.calibrate import hand_designs, scripted

    def ok(design, seed):
        sim = Sim(design, "course", seed)
        while not sim.done:
            sim.step(scripted(sim))
        return sim.success

    hand = hand_designs()
    assert all(ok(hand["long car"], s) for s in range(3))
    assert not any(ok(hand["big car"], s) for s in range(3))  # too tall for the tunnel
    assert not any(ok(hand["small car"], s) for s in range(3))  # falls into the gap


def test_demo_plays_episodes_and_saves_a_recording(tmp_path):
    from codesign.demo import episodes, play
    from codesign.models import Controller, get_state
    import pickle
    agent = {"label": "car", "task": "course", "dim": 32, "layers": 1, "design": car(),
             "state": get_state(Controller(32, 1)), "final_fitness": 0.0, "final_success": 0.0}
    frames, wins = episodes([agent, agent], n_episodes=2, first=0, speed=50, hold=1)
    assert len(wins) == 2 and wins[0] == wins[1]  # same body and weights, same layouts
    assert all(len(f[0]) == 2 for f in frames)
    path = tmp_path / "a.pkl"
    path.write_bytes(pickle.dumps(agent))
    play([path], n_episodes=1, first=0, save=tmp_path / "d.gif", speed=50, fps=5)
    assert (tmp_path / "d.gif").stat().st_size > 0
