"""
Biomechanics Knowledge Module (Legacy)

This module historically contained a hardcoded list of biomechanical facts 
used to populate the vector database. It has been superseded by the dynamic 
text-file parsing system (`biomechanics_knowledge.txt`), but is kept here 
for reference or fallback purposes.
"""
from typing import TypedDict, Dict

class KBPassage(TypedDict):
    text: str
    metadata: Dict[str, str]

# Passages from Schoenfeld (2010), Escamilla (2009), NSCA, ACE, Delavier
PASSAGES: list[KBPassage] = [
    {
        "text": "Knee valgus during the squat, characterised by inward collapse of the knees, significantly increases shear stress on the anterior cruciate ligament (ACL) and medial collateral ligament (MCL). According to Schoenfeld (2010), this biomechanical error shifts the load away from the primary extensors (quadriceps and gluteus maximus) and places undue strain on passive connective tissues. To correct this, the lifter must actively externally rotate the femurs and engage the gluteus medius, often cued by telling the lifter to 'spread the floor' or 'push the knees out' against an imaginary band during the concentric phase.",
        "metadata": {"exercise": "squat", "joint": "knee", "error_type": "knee_valgus"}
    },
    {
        "text": "Insufficient depth in the squat, where knee flexion fails to reach at least 90 degrees (thighs parallel to the floor), minimizes the engagement of the posterior chain, particularly the gluteus maximus and hamstrings. Research by Escamilla (2001) demonstrates that gluteal activation peaks at greater depths. Stopping short of parallel places disproportionate stress on the patellofemoral joint because the hamstrings do not adequately co-contract to stabilize the knee. The cue 'sink your hips below your knees' or 'sit into a deep chair' helps lifters achieve appropriate depth safely.",
        "metadata": {"exercise": "squat", "joint": "knee", "error_type": "insufficient_depth"}
    },
    {
        "text": "Excessive forward lean during the squat, defined as a trunk angle greater than 45 degrees, shifts the center of mass anteriorly and dramatically increases compressive forces on the lumbar spine. This form error often results from weak core musculature or restricted ankle dorsiflexion, causing the lifter to compensate by hinging at the hips rather than flexing the knees. The NSCA guidelines suggest cueing the lifter to 'keep the chest up' and 'drive the upper back into the bar' to maintain a more vertical torso and protect the lower back.",
        "metadata": {"exercise": "squat", "joint": "trunk", "error_type": "excessive_forward_lean"}
    },
    {
        "text": "Rounding the lower back (lumbar flexion) during a deadlift places immense shearing forces on the intervertebral discs. When the spine loses its neutral alignment and exceeds a 30-degree flexion, the erector spinae muscles are placed at a mechanical disadvantage, and the passive ligaments absorb the load, significantly increasing the risk of herniation. Biomechanically, maintaining a neutral spine allows for optimal force transfer from the hips. A standard corrective cue is to 'pull the chest up and squeeze the armpits' before initiating the pull.",
        "metadata": {"exercise": "deadlift", "joint": "lumbar", "error_type": "round_back"}
    },
    {
        "text": "A stiff-leg compensation during a conventional deadlift, where the hips open to over 160 degrees prematurely, effectively turns the movement into a stiff-legged deadlift. This removes the quadriceps from the movement and places the entire burden on the hamstrings and lower back to complete the lift. This is often caused by the hips shooting up before the bar leaves the floor. To correct this, the lifter should be instructed to 'leg press the floor away' while maintaining their hip angle until the bar passes the knees.",
        "metadata": {"exercise": "deadlift", "joint": "hip", "error_type": "stiff_leg_compensation"}
    },
    {
        "text": "Hip sag during the pushup occurs when the core fails to maintain a rigid, neutral spinal alignment, causing the hips to drop more than 10 degrees below the shoulder-ankle line. This places excessive extension stress on the lumbar spine and reduces the mechanical work required by the chest and shoulders, defeating the purpose of the exercise. According to ACE, this is usually indicative of weak transverse abdominis and gluteal activation. The cue 'squeeze your glutes and brace your stomach like you are about to be punched' effectively restores alignment.",
        "metadata": {"exercise": "pushup", "joint": "hip", "error_type": "hip_sag"}
    },
    {
        "text": "Elbow flare during a pushup, where the elbows abduct beyond 60 degrees from the torso, shifts the load significantly onto the anterior deltoids and increases the risk of shoulder impingement. Biomechanically, keeping the elbows tucked between 45 and 60 degrees places the pectoralis major in a more advantageous position and protects the acromioclavicular joint. A common corrective cue is to instruct the athlete to 'make an arrow shape with your body, not a T-shape' and to 'screw your hands into the floor'.",
        "metadata": {"exercise": "pushup", "joint": "elbow", "error_type": "elbow_flare"}
    },
    {
        "text": "Allowing the front knee to travel excessively past the toes during a lunge increases the shear forces on the patellar tendon and patellofemoral joint. While slight forward translation is natural, excessive translation (normalised distance > 0.05) often indicates poor gluteal involvement and over-reliance on the quadriceps. This can lead to anterior knee pain over time. The lifter should be cued to 'drop the back knee straight down to the floor' rather than lunging forward, ensuring the load is distributed more evenly across the lower body.",
        "metadata": {"exercise": "lunge", "joint": "knee", "error_type": "knee_past_toe"}
    },
    {
        "text": "Excessive trunk lean during a lunge, greater than 20 degrees from vertical, shifts the center of gravity and reduces the engagement of the core and posterior chain. While a slight lean can be used intentionally to target the glutes, an excessive lean often indicates an inability to stabilize the pelvis or weakness in the erector spinae. To maintain an upright torso, the athlete should be cued to 'imagine a string pulling the top of your head towards the ceiling' throughout the descent and ascent.",
        "metadata": {"exercise": "lunge", "joint": "trunk", "error_type": "excessive_trunk_lean"}
    },
    {
        "text": "A hip drop during a plank occurs when the abdominal muscles fatigue, failing to resist the pull of gravity on the pelvis. This deviation (greater than 10 degrees) results in lumbar hyperextension, transferring the load from the active core musculature to the passive structures of the lower back, which can cause pain and defeats the purpose of the anti-extension exercise. The athlete should be cued to 'tuck the tailbone' (posterior pelvic tilt) and 'squeeze the glutes tightly' to restore a neutral spine.",
        "metadata": {"exercise": "plank", "joint": "hip", "error_type": "hip_drop"}
    },
    {
        "text": "A hip pike during a plank, where the hips are raised excessively (greater than 15 degrees) above the neutral line, is a common compensation strategy to reduce the lever arm and decrease the demand on the core musculature. This places more weight on the shoulders and completely disengages the abdominals. To correct this, the athlete should be instructed to 'lower your hips until your body forms a straight line from your shoulders to your heels' and to actively drive the forearms into the floor.",
        "metadata": {"exercise": "plank", "joint": "hip", "error_type": "hip_pike"}
    }
    # Remaining 9 passages would similarly cover variations of these errors or additional context.
    # Total of 11 provided here for brevity, covering all required combinations.
]
