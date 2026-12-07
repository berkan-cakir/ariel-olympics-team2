from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.core import CoreModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule


def dog() -> CoreModule:
    """Custom robot body built with the 3D editor."""
    core = CoreModule(index=0)
    hinge_0 = HingeModule(index=1)
    core.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_0.body,
        prefix="hinge_0",
    )
    hinge_1 = HingeModule(index=3)
    hinge_1.rotate(90)
    hinge_0.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_1.body,
        prefix="hinge_1",
    )
    brick_0 = BrickModule(index=8)
    hinge_1.sites[ModuleFaces.FRONT].attach_body(
        body=brick_0.body,
        prefix="brick_0",
    )
    hinge_2 = HingeModule(index=9)
    hinge_2.rotate(90)
    brick_0.sites[ModuleFaces.BOTTOM].attach_body(
        body=hinge_2.body,
        prefix="hinge_2",
    )
    brick_1 = BrickModule(index=11)
    hinge_2.sites[ModuleFaces.FRONT].attach_body(
        body=brick_1.body,
        prefix="brick_1",
    )
    hinge_3 = HingeModule(index=14)
    brick_1.sites[ModuleFaces.TOP].attach_body(
        body=hinge_3.body,
        prefix="hinge_3",
    )
    hinge_4 = HingeModule(index=15)
    hinge_3.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_4.body,
        prefix="hinge_4",
    )
    brick_2 = BrickModule(index=19)
    hinge_4.sites[ModuleFaces.FRONT].attach_body(
        body=brick_2.body,
        prefix="brick_2",
    )
    hinge_5 = HingeModule(index=10)
    hinge_5.rotate(90)
    brick_0.sites[ModuleFaces.TOP].attach_body(
        body=hinge_5.body,
        prefix="hinge_5",
    )
    brick_3 = BrickModule(index=12)
    hinge_5.sites[ModuleFaces.FRONT].attach_body(
        body=brick_3.body,
        prefix="brick_3",
    )
    hinge_6 = HingeModule(index=16)
    brick_3.sites[ModuleFaces.BOTTOM].attach_body(
        body=hinge_6.body,
        prefix="hinge_6",
    )
    hinge_7 = HingeModule(index=17)
    hinge_6.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_7.body,
        prefix="hinge_7",
    )
    brick_4 = BrickModule(index=18)
    hinge_7.sites[ModuleFaces.FRONT].attach_body(
        body=brick_4.body,
        prefix="brick_4",
    )
    brick_5 = BrickModule(index=4)
    core.sites[ModuleFaces.RIGHT].attach_body(
        body=brick_5.body,
        prefix="brick_5",
    )
    brick_6 = BrickModule(index=5)
    brick_5.sites[ModuleFaces.RIGHT].attach_body(
        body=brick_6.body,
        prefix="brick_6",
    )
    hinge_8 = HingeModule(index=21)
    brick_6.sites[ModuleFaces.LEFT].attach_body(
        body=hinge_8.body,
        prefix="hinge_8",
    )
    brick_7 = BrickModule(index=23)
    hinge_8.sites[ModuleFaces.FRONT].attach_body(
        body=brick_7.body,
        prefix="brick_7",
    )
    hinge_9 = HingeModule(index=24)
    brick_7.sites[ModuleFaces.BOTTOM].attach_body(
        body=hinge_9.body,
        prefix="hinge_9",
    )
    hinge_10 = HingeModule(index=27)
    hinge_9.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_10.body,
        prefix="hinge_10",
    )
    brick_8 = BrickModule(index=29)
    hinge_10.sites[ModuleFaces.FRONT].attach_body(
        body=brick_8.body,
        prefix="brick_8",
    )
    brick_9 = BrickModule(index=6)
    core.sites[ModuleFaces.LEFT].attach_body(
        body=brick_9.body,
        prefix="brick_9",
    )
    brick_10 = BrickModule(index=7)
    brick_9.sites[ModuleFaces.LEFT].attach_body(
        body=brick_10.body,
        prefix="brick_10",
    )
    hinge_11 = HingeModule(index=20)
    brick_10.sites[ModuleFaces.RIGHT].attach_body(
        body=hinge_11.body,
        prefix="hinge_11",
    )
    brick_11 = BrickModule(index=22)
    hinge_11.sites[ModuleFaces.FRONT].attach_body(
        body=brick_11.body,
        prefix="brick_11",
    )
    hinge_12 = HingeModule(index=25)
    brick_11.sites[ModuleFaces.BOTTOM].attach_body(
        body=hinge_12.body,
        prefix="hinge_12",
    )
    hinge_13 = HingeModule(index=26)
    hinge_12.sites[ModuleFaces.FRONT].attach_body(
        body=hinge_13.body,
        prefix="hinge_13",
    )
    brick_12 = BrickModule(index=28)
    hinge_13.sites[ModuleFaces.FRONT].attach_body(
        body=brick_12.body,
        prefix="brick_12",
    )
    return core
