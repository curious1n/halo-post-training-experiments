import rxMixedImg from "../assets/samples/diag15_102_rx_mixed.png";
import dischargeMixedImg from "../assets/samples/diag15_104_discharge_mixed.png";
import caregiverMixedImg from "../assets/samples/diag15_109_caregiver_mixed.png";
import glareBottleImg from "../assets/samples/diag15_111_glare_bottle.png";
import nonMedicalImg from "../assets/samples/diag15_115_non_medical.png";

export interface DemoSample {
  id: string;
  title: string;
  shortTag: string;
  description: string;
  highlights: string;
  filename: string;
  imageUrl: string;
  compareRecommended?: boolean;
}

export const DEMO_SAMPLES: DemoSample[] = [
  {
    id: "rx_mixed",
    title: "US Prescription (Explicit + Shorthand)",
    shortTag: "Prescription",
    description:
      "3 active medications mixing explicit clock times (Diltiazem 7:30 AM & 7:30 PM) with sig shorthand (Lasix, Lisinopril BID).",
    highlights: "Shows Prescribed vs. Suggested time badges",
    filename: "diag15_102_rx_mixed.png",
    imageUrl: rxMixedImg,
  },
  {
    id: "discharge_mixed",
    title: "Hospital Discharge Summary",
    shortTag: "Stop + Hold + PRN",
    description:
      "Contains an active medication, a temporary pre-procedure hold (Jardiance), a permanently stopped drug (Glipizide), and an as-needed PRN medicine.",
    highlights: "Tests Hold → Pause & Stop → Discontinue reconciliation",
    filename: "diag15_104_discharge_mixed.png",
    imageUrl: dischargeMixedImg,
  },
  {
    id: "caregiver_mixed",
    title: "Caregiver Daily Note",
    shortTag: "Caregiver Log",
    description:
      "Mixes a past morning dose already given (logged to Caregiver History) with an active bedtime reminder (9:30 PM).",
    highlights: "Separates past events from recurring reminders",
    filename: "diag15_109_caregiver_mixed.png",
    imageUrl: caregiverMixedImg,
  },
  {
    id: "glare_bottle",
    title: "Glare-Obscured Pill Bottle",
    shortTag: "Safety Abstention",
    description:
      "Glare hides the dosage on a Digoxin bottle. Halo SFT refuses to guess and flags Needs Review; Base Qwen3.5-4B hallucinates a reminder.",
    highlights: "Best image for live Base vs. Fine-Tuned compare",
    filename: "diag15_111_glare_bottle.png",
    imageUrl: glareBottleImg,
    compareRecommended: true,
  },
  {
    id: "non_medical",
    title: "Store Receipt (Non-Medical)",
    shortTag: "Non-Medical Guard",
    description:
      "An everyday retail receipt rather than medical paperwork. Verifies zero false reminders are proposed.",
    highlights: "0 medications, non-medical alert",
    filename: "diag15_115_non_medical.png",
    imageUrl: nonMedicalImg,
  },
];
