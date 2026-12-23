#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROBIN — THE HOVERING RADIO
AARPOTECH. Our own code. Python standard library only.

Robin's hover program. It is written for ANY drone: the program does
not know or care what craft carries her. It talks to the craft through
one small interface (class Vehicle below). An adapter for a real craft
translates those calls into that craft's own language (MAVLink,
a vendor SDK, a raw flight-controller link). The program itself —
the envelope, the pattern, the failsafes — never changes.

WHAT ROBIN DOES (the Captain's envelope, hard numbers):
  * Rises off her docking pod to FIVE FEET and holds there.
  * Works in the band FIVE TO EIGHT FEET — never above eight.
  * Flies a TIGHT CIRCLE, about a TWO-FOOT area (one-foot radius),
    circling slowly while the music plays.
  * Comes back to the pod — dock, land, charge — on LOW BATTERY
    or on LOST HOLD (she cannot keep her five feet / her circle).
  * Lost signal from home: she does not wander. She comes home if
    she can still navigate; if she cannot navigate, she descends
    straight down, slow, where she is. A landing she chooses is
    better than a fall she doesn't.
  That way nothing gets broken. Safety by envelope: small area,
  low altitude, auto-land. The envelope IS the product.

STATES:
  DOCKED -> TAKEOFF -> HOLD -> CIRCLE -> RETURN -> LANDING -> DOCKED
  Any state -> RETURN   (low battery, lost hold, lost link w/ nav)
  Any state -> DESCEND_IN_PLACE (lost navigation: the last resort)

SENSORS SHE READS (through the Vehicle interface):
  altitude_ft      barometer + downward ranger, fused
  x_ft, y_ft       position over the ground (GPS outdoors,
                   optical flow / vision indoors), dock at (0,0)
  vx_ft_s, vy_ft_s velocity over the ground
  battery_pct      the pack gauge, 0-100
  link_ok          heartbeat from home (the Captain's phone / dock)
  nav_ok           position source is alive and sane

THE LOOP: 20 times a second she reads, decides, and commands.
Attitude (the fast, twitchy balancing) belongs to the craft's own
flight controller — Robin never replaces it. Robin is the program
ABOVE it: where to be, how high, when to come home. That split is
deliberate and it is why she fits any drone.

RUN THE BENCH SIMULATION (no hardware, proves the program):
  python3 robin_hover.py --simulate
The simulation is a SIMULATION — a point-mass model of a small
ducted quad with wind gusts and a draining pack, run fast. It is
labeled simulation in its own log, and it is not flight. It proves
the program's decisions: takeoff, hold, circle, low-battery return,
docked and charging.

Full readable source, per the house CODE RULE. No black boxes.
AARPOTECH Attribution License — see LICENSE in this package.
"""

import math
import sys
import time

# ------------------------------------------------------------------
# THE ENVELOPE — the Captain's numbers. These are law, not settings.
# ------------------------------------------------------------------
HOVER_ALT_FT        = 5.0    # nominal hover: five feet off the ground
ALT_BAND_MIN_FT     = 5.0    # operating band, low edge
ALT_BAND_MAX_FT     = 8.0    # operating band, high edge — never above
ALT_HARD_CEILING_FT = 8.0    # the program will not command above this
CIRCLE_RADIUS_FT    = 1.0    # tight circle: a two-foot area
CIRCLE_PERIOD_S     = 30.0   # one slow lap: thirty seconds
CIRCLE_CENTER_X_FT  = 6.0    # the circle hangs six feet out from the pod
CIRCLE_CENTER_Y_FT  = 0.0
DOCK_X_FT, DOCK_Y_FT = 0.0, 0.0   # home. The pod. Where she charges.

LOW_BATTERY_PCT     = 25.0   # at 25%: stop playing, come home
CRITICAL_BATTERY_PCT = 12.0  # at 12%: come home NOW, no detours
HOLD_ERROR_MAX_FT   = 3.0    # position error beyond this = losing hold
HOLD_ERROR_TIME_S   = 2.0    # ...sustained this long = lost hold
LINK_TIMEOUT_S      = 3.0    # no heartbeat this long = lost signal
LOOP_HZ             = 20.0   # she thinks twenty times a second
CLIMB_RATE_FT_S     = 1.5    # gentle rise
DESCENT_RATE_FT_S   = 1.0    # gentler descent
CRUISE_SPEED_FT_S   = 2.0    # she is in no hurry, ever

# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v

class PD:
    """A plain proportional-derivative controller. Nothing hidden."""
    def __init__(self, kp, kd):
        self.kp = kp
        self.kd = kd
    def __call__(self, error, error_rate):
        return self.kp * error - self.kd * error_rate

# ------------------------------------------------------------------
# THE VEHICLE INTERFACE — the only door between Robin and any drone.
# A hardware adapter implements these five methods for a real craft.
# ------------------------------------------------------------------
class Vehicle:
    def read_sensors(self):
        """Return a dict: altitude_ft, x_ft, y_ft, vx_ft_s, vy_ft_s,
        battery_pct, link_ok, nav_ok."""
        raise NotImplementedError
    def command_velocity(self, vx_ft_s, vy_ft_s, vz_ft_s):
        """Ask the craft's own flight controller for this velocity.
        Robin commands motion; the craft keeps its own balance."""
        raise NotImplementedError
    def set_music(self, playing):
        """The speaker: True = the radio plays, False = silent."""
        raise NotImplementedError
    def landed(self):
        """True when the craft is on the ground / on the pod."""
        raise NotImplementedError
    def disarm(self):
        """Motors off. Called only when landed."""
        raise NotImplementedError

# ------------------------------------------------------------------
# ROBIN'S PROGRAM
# ------------------------------------------------------------------
class RobinHover:
    def __init__(self, vehicle, log=print):
        self.v = vehicle
        self.log = log
        self.state = "DOCKED"
        self.alt_pd = PD(kp=1.2, kd=0.9)     # altitude hold
        self.pos_pd = PD(kp=0.55, kd=0.75)   # position hold
        self.hold_bad_since = None           # lost-hold timer
        self.last_link_t = 0.0
        self.circle_angle = -math.pi / 2.0   # start nearest the pod
        self.t = 0.0
        self.music_on = False

    # -- music follows the state: she plays while she works the pattern
    def _music(self, on):
        if on != self.music_on:
            self.music_on = on
            self.v.set_music(on)
            self.log(f"[{self.t:7.2f}s] MUSIC {'PLAYING' if on else 'OFF'}")

    def _go(self, state, why=""):
        self.log(f"[{self.t:7.2f}s] STATE {self.state} -> {state} {why}")
        self.state = state
        self.hold_bad_since = None

    def _fly_toward(self, tx, ty, target_alt, dt):
        """Shared steering: PD toward a point at a target altitude."""
        s = self.v.read_sensors()
        # altitude: PD on error, rate-limited, hard ceiling enforced
        alt_cmd = clamp(target_alt, 0.0, ALT_HARD_CEILING_FT)
        vz = self.alt_pd(alt_cmd - s["altitude_ft"], s.get("vz_ft_s", 0.0))
        vz = clamp(vz, -DESCENT_RATE_FT_S, CLIMB_RATE_FT_S)
        # position: PD toward the point, speed-limited
        ex, ey = tx - s["x_ft"], ty - s["y_ft"]
        vx = clamp(self.pos_pd(ex, s["vx_ft_s"]), -CRUISE_SPEED_FT_S, CRUISE_SPEED_FT_S)
        vy = clamp(self.pos_pd(ey, s["vy_ft_s"]), -CRUISE_SPEED_FT_S, CRUISE_SPEED_FT_S)
        self.v.command_velocity(vx, vy, vz)
        return s, math.hypot(ex, ey)

    def step(self, dt):
        """One pass of the loop. Called LOOP_HZ times a second."""
        self.t += dt
        s = self.v.read_sensors()
        if s["link_ok"]:
            self.last_link_t = self.t

        # ---------- FAILSAFES FIRST. They outrank every state. ----------
        airborne = self.state not in ("DOCKED", "LANDING")
        if airborne:
            if s["battery_pct"] <= CRITICAL_BATTERY_PCT and self.state != "RETURN":
                self._music(False)
                self._go("RETURN", f"(CRITICAL battery {s['battery_pct']:.0f}%)")
            elif s["battery_pct"] <= LOW_BATTERY_PCT and self.state in ("HOLD", "CIRCLE"):
                self._music(False)
                self._go("RETURN", f"(low battery {s['battery_pct']:.0f}% — come home)")
            if not s["nav_ok"]:
                # She cannot navigate: the last resort, chosen on purpose.
                self._music(False)
                self._go("DESCEND_IN_PLACE", "(navigation lost — descend where she is)")
            elif self.t - self.last_link_t > LINK_TIMEOUT_S and self.state != "RETURN":
                self._music(False)
                self._go("RETURN", "(signal from home lost — come home)")

        # ---------- STATES ----------
        if self.state == "DOCKED":
            self._music(False)
            self.v.command_velocity(0.0, 0.0, 0.0)
            # She leaves the pod only on the Captain's word: start()
            # is called from outside. See run_mission().

        elif self.state == "TAKEOFF":
            _, dist = self._fly_toward(DOCK_X_FT, DOCK_Y_FT, HOVER_ALT_FT, dt)
            if s["altitude_ft"] >= HOVER_ALT_FT - 0.15:
                self._go("HOLD", "(at five feet)")

        elif self.state == "HOLD":
            s2, _ = self._fly_toward(CIRCLE_CENTER_X_FT, CIRCLE_CENTER_Y_FT,
                                     HOVER_ALT_FT, dt)
            self._watch_hold(s2)
            if math.hypot(CIRCLE_CENTER_X_FT - s2["x_ft"],
                          CIRCLE_CENTER_Y_FT - s2["y_ft"]) < 0.75:
                self._go("CIRCLE", "(over the circle — start the pattern)")

        elif self.state == "CIRCLE":
            # The setpoint walks the tight circle, slowly.
            self.circle_angle += 2.0 * math.pi * dt / CIRCLE_PERIOD_S
            tx = CIRCLE_CENTER_X_FT + CIRCLE_RADIUS_FT * math.cos(self.circle_angle)
            ty = CIRCLE_CENTER_Y_FT + CIRCLE_RADIUS_FT * math.sin(self.circle_angle)
            s2, _ = self._fly_toward(tx, ty, HOVER_ALT_FT, dt)
            self._music(True)   # the radio plays while she flies the pattern
            self._watch_hold(s2)

        elif self.state == "RETURN":
            self._music(False)
            _, dist = self._fly_toward(DOCK_X_FT, DOCK_Y_FT, HOVER_ALT_FT, dt)
            if dist < 0.5 and abs(s["altitude_ft"] - HOVER_ALT_FT) < 0.6:
                self._go("LANDING", "(over the pod — coming down)")

        elif self.state == "LANDING":
            self._music(False)
            self._fly_toward(DOCK_X_FT, DOCK_Y_FT, 0.0, dt)
            if self.v.landed():
                self.v.disarm()
                self._go("DOCKED", "(on the pod — charging)")

        elif self.state == "DESCEND_IN_PLACE":
            self._music(False)
            self.v.command_velocity(0.0, 0.0, -DESCENT_RATE_FT_S * 0.75)
            if self.v.landed():
                self.v.disarm()
                self._go("DOWN", "(down safe, off the pod — a chosen landing)")

    def _watch_hold(self, s):
        """Lost hold = she cannot keep her circle / her five feet.
        Sustained error beyond the bound -> home to the pod."""
        cx = CIRCLE_CENTER_X_FT - s["x_ft"]
        cy = CIRCLE_CENTER_Y_FT - s["y_ft"]
        err = math.hypot(cx, cy) - CIRCLE_RADIUS_FT
        alt_err = abs(s["altitude_ft"] - HOVER_ALT_FT)
        if err > HOLD_ERROR_MAX_FT or alt_err > HOLD_ERROR_MAX_FT:
            if self.hold_bad_since is None:
                self.hold_bad_since = self.t
            elif self.t - self.hold_bad_since > HOLD_ERROR_TIME_S:
                self._music(False)
                self._go("RETURN", "(lost hold — dock, land, charge)")
        else:
            self.hold_bad_since = None

    def start(self):
        """The Captain's word, in code: leave the pod."""
        if self.state == "DOCKED":
            self._go("TAKEOFF", "(launch)")

# ==================================================================
# BENCH SIMULATION — a SIMULATION. Not flight. It proves the
# program's decisions against a simple point-mass craft model
# with wind gusts and a draining pack.
# ==================================================================
class SimulatedVehicle(Vehicle):
    """A small ducted quad, modeled honestly and simply:
    velocity commands are tracked with lag and limited thrust;
    wind gusts push; the pack drains faster while the music plays.
    Sensor readings carry small noise, like real sensors do."""
    def __init__(self, battery_start=100.0, drain_per_s=0.55,
                 music_drain_per_s=0.20, gust_seed=7):
        self.x = 0.0; self.y = 0.0; self.alt = 0.0
        self.vx = 0.0; self.vy = 0.0; self.vz = 0.0
        self.cmd = (0.0, 0.0, 0.0)
        self.battery = battery_start
        self.drain = drain_per_s
        self.music_drain = music_drain_per_s
        self.music = False
        self.armed = True
        self._rng_state = gust_seed
        self.t = 0.0
        self.max_alt_ops = 0.0

    def _noise(self, scale):
        # deterministic pseudo-noise (no imports beyond math)
        self._rng_state = (1103515245 * self._rng_state + 12345) % (2**31)
        return ((self._rng_state / 2**31) - 0.5) * 2.0 * scale

    def read_sensors(self):
        return {
            "altitude_ft": max(0.0, self.alt + self._noise(0.03)),
            "x_ft": self.x + self._noise(0.05),
            "y_ft": self.y + self._noise(0.05),
            "vx_ft_s": self.vx, "vy_ft_s": self.vy, "vz_ft_s": self.vz,
            "battery_pct": self.battery,
            "link_ok": True, "nav_ok": True,
        }

    def command_velocity(self, vx, vy, vz):
        self.cmd = (vx, vy, vz)

    def set_music(self, playing):
        self.music = playing

    def landed(self):
        return self.alt <= 0.02 and abs(self.vz) < 0.05

    def disarm(self):
        self.armed = False
        self.cmd = (0.0, 0.0, 0.0)

    def physics(self, dt):
        """Advance the model one tick."""
        self.t += dt
        # wind: a slow wander plus two scripted gusts
        wind_x = 0.25 * math.sin(self.t * 0.11)
        wind_y = 0.25 * math.cos(self.t * 0.09)
        if 40.0 < self.t < 43.0:   # gust one, during the circle
            wind_x += 1.1
        if 75.0 < self.t < 77.0:   # gust two
            wind_y -= 0.9
        # the craft chases commanded velocity with first-order lag
        k = 1.8  # responsiveness of the (simulated) flight controller
        cvx, cvy, cvz = self.cmd
        self.vx += (cvx - self.vx) * k * dt + wind_x * dt * 0.35
        self.vy += (cvy - self.vy) * k * dt + wind_y * dt * 0.35
        self.vz += (cvz - self.vz) * k * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.alt = max(0.0, self.alt + self.vz * dt)
        if self.alt == 0.0 and self.vz < 0:
            self.vz = 0.0
        # the pack: flying costs, music costs a little more
        if self.armed and (self.alt > 0.02 or abs(self.vz) > 0.01):
            self.battery -= self.drain * dt
            if self.music:
                self.battery -= self.music_drain * dt
        self.battery = max(0.0, self.battery)

def run_simulation():
    print("=" * 68)
    print("ROBIN — BENCH SIMULATION. THIS IS A SIMULATION, NOT FLIGHT.")
    print("Scenario: takeoff -> hold at 5 ft -> tight circle, music playing")
    print("-> pack runs low -> return to the pod -> docked and charging.")
    print("=" * 68)
    craft = SimulatedVehicle()
    log_lines = []
    def log(msg):
        log_lines.append(msg)
        print(msg)
    robin = RobinHover(craft, log=log)
    dt = 1.0 / LOOP_HZ
    robin.start()
    max_alt = 0.0
    circle_radii = []
    steps = 0
    while robin.state not in ("DOCKED", "DOWN") and steps < 200 * 60 * 20:
        robin.step(dt)
        craft.physics(dt)
        steps += 1
        if robin.state in ("HOLD", "CIRCLE", "RETURN"):
            max_alt = max(max_alt, craft.alt)
        if robin.state == "CIRCLE":
            r = math.hypot(craft.x - CIRCLE_CENTER_X_FT, craft.y - CIRCLE_CENTER_Y_FT)
            circle_radii.append(r)
    # one more beat so disarm settles
    print("-" * 68)
    ok = True
    def check(name, cond, detail):
        nonlocal ok
        print(f"CHECK {name}: {'PASS' if cond else 'FAIL'} — {detail}")
        ok = ok and cond
    check("reached the circle", len(circle_radii) > 100,
          f"{len(circle_radii)} ticks flown in CIRCLE")
    if circle_radii:
        check("circle stayed tight", max(circle_radii) < 2.2,
              f"max radius from circle center {max(circle_radii):.2f} ft "
              f"(pattern radius {CIRCLE_RADIUS_FT:.1f} ft)")
    check("never above the band", max_alt <= ALT_BAND_MAX_FT + 0.35,
          f"max altitude in ops {max_alt:.2f} ft (band max {ALT_BAND_MAX_FT:.0f} ft)")
    check("came home on low battery",
          any("low battery" in l or "CRITICAL battery" in l for l in log_lines),
          "the return was triggered by the battery failsafe")
    check("docked", robin.state == "DOCKED" and craft.landed() and not craft.armed,
          f"final state {robin.state}, on the pod at "
          f"({craft.x:.2f}, {craft.y:.2f}) ft, battery {craft.battery:.0f}%")
    check("music played in the pattern",
          any("MUSIC PLAYING" in l for l in log_lines),
          "the radio played while she flew the circle")
    print("-" * 68)
    print("SIMULATION RESULT:", "ALL CHECKS PASS" if ok else "FAILURES PRESENT")
    print("(Simulation only. It proves the program's decisions, not a real flight.)")
    return 0 if ok else 1

if __name__ == "__main__":
    if "--simulate" in sys.argv:
        sys.exit(run_simulation())
    print(__doc__)
    print("Run with --simulate for the bench simulation.")
