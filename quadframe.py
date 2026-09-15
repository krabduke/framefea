#!/usr/bin/env python3
"""Build and analyse a quadcopter frame.

The question this exists to answer: does the first structural mode of an
airframe sit near the frequency its motors excite? If it does, the gyro sees a
resonance the filters cannot remove, because the thing resonating is the frame
the gyro is bolted to.

Motor order frequency is simply rotation rate. A 5-inch quad on 6S spins
somewhere around 25,000 rpm unloaded, so roughly 250-450 Hz in flight, and
propeller passing frequency is that times the blade count.
"""
from __future__ import annotations

import argparse
import math

from frame import MATERIALS, Frame, Section


def hexacopter_arm_positions(count: int, radius: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(2 * math.pi * i / count),
             radius * math.sin(2 * math.pi * i / count)) for i in range(count)]


def build_quad(arm_length: float = 0.115, arm_width: float = 0.010,
               arm_thickness: float = 0.004, plate_size: float = 0.035,
               plate_thickness: float = 0.002, material: str = "cf-plate",
               arm_elements: int = 4) -> Frame:
    """An X-configuration quad: a central plate with four arms.

    Arms are split into several elements each, because one element per arm
    cannot represent the curvature of a bending mode and pushes every frequency
    high.
    """
    frame = Frame()
    arm_section = Section.rectangle(arm_width, arm_thickness, "arm")
    plate_section = Section.rectangle(plate_size, plate_thickness, "plate")

    frame.add_node("hub", 0.0, 0.0, 0.0)

    for index, angle_deg in enumerate((45, 135, 225, 315)):
        angle = math.radians(angle_deg)
        for step in range(1, arm_elements + 1):
            radius = arm_length * step / arm_elements
            frame.add_node(f"a{index}_{step}",
                           radius * math.cos(angle), radius * math.sin(angle), 0.0)

        previous = "hub"
        for step in range(1, arm_elements + 1):
            current = f"a{index}_{step}"
            # The innermost segment is the plate, which is stiffer than the arm.
            section = plate_section if step == 1 else arm_section
            frame.add_element(f"e{index}_{step}", previous, current,
                              material, section)
            previous = current

    return frame


def motor_nodes(frame: Frame) -> list[str]:
    return [n for n in frame.nodes if n.startswith("a") and n.endswith(
        str(max(int(k.split("_")[1]) for k in frame.nodes if k.startswith("a"))))]


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse a quadcopter frame.")
    ap.add_argument("--arm-length", type=float, default=0.115)
    ap.add_argument("--arm-width", type=float, default=0.010)
    ap.add_argument("--arm-thickness", type=float, default=0.004)
    ap.add_argument("--material", default="cf-plate", choices=sorted(MATERIALS))
    ap.add_argument("--thrust", type=float, default=9.5,
                    help="thrust per motor, N")
    ap.add_argument("--rpm", type=float, default=25000.0,
                    help="motor speed for the resonance check")
    ap.add_argument("--blades", type=int, default=3)
    args = ap.parse_args()

    frame = build_quad(args.arm_length, args.arm_width, args.arm_thickness,
                       material=args.material)
    tips = motor_nodes(frame)

    # The hub is held; the arms carry thrust at their tips. This is the
    # loadcase of a quad hanging under its own thrust, not a crash.
    frame.fix("hub")
    for tip in tips:
        frame.load(tip, uz=args.thrust)

    print(f"\n  {args.material} arm {args.arm_length * 1000:.0f}mm, "
          f"{args.arm_width * 1000:.0f}x{args.arm_thickness * 1000:.1f}mm section")
    print(frame.describe())

    result = frame.solve()
    node, deflection = result.max_displacement()
    element, safety = result.min_safety_factor()

    print(f"\n  STATIC, {args.thrust:.1f}N per motor\n")
    print(f"    tip deflection      {deflection * 1000:>8.3f} mm  at {node}")
    print(f"    worst safety factor {safety:>8.2f}  in {element}")
    if safety < 2:
        print(f"    Under 2 on a part that gets crashed. Thicken it.")

    strut, utilisation = result.max_buckling_utilisation()
    if strut:
        print(f"    worst buckling      {utilisation:>8.2%}  in {strut}")
    else:
        print(f"    worst buckling         no member is in compression")

    print(f"\n  MODAL\n")
    modes = frame.modes(count=6)
    order_hz = args.rpm / 60.0
    blade_hz = order_hz * args.blades

    print(f"    motor order         {order_hz:>8.1f} Hz")
    print(f"    blade passing       {blade_hz:>8.1f} Hz\n")
    print(f"    {'mode':>6} {'frequency':>12}   nearest excitation")
    print("    " + "-" * 52)

    for index, mode in enumerate(modes, start=1):
        margins = {"motor order": abs(mode.frequency_hz - order_hz) / order_hz,
                   "blade passing": abs(mode.frequency_hz - blade_hz) / blade_hz}
        nearest = min(margins, key=margins.get)
        margin = margins[nearest]
        flag = "  <-- within 20%" if margin < 0.20 else ""
        print(f"    {index:>6} {mode.frequency_hz:>10.1f} Hz   "
              f"{nearest} {margin * 100:>5.1f}% away{flag}")

    lowest = modes[0].frequency_hz if modes else 0.0
    print(f"\n  The first mode is at {lowest:.0f} Hz. If your blackbox gyro trace")
    print(f"  has an unexplained peak near there that scales with throttle,")
    print(f"  this is a candidate for what it is.\n")
    print("  Caveat: an idealised frame. Joints are rigid, hardware mass is")
    print("  ignored, and carbon plate is treated as isotropic when it is not.")
    print("  Treat the number as an order of magnitude, not a measurement.\n")


if __name__ == "__main__":
    main()
