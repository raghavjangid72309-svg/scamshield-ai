// Example messages for the "try one" buttons. Written for this demo; numbers and links are invented.
export type Example = { label: string; text: string };

export const examples: Example[] = [
  {
    label: "KYC expiry (English)",
    text: "Dear customer, your SBI account KYC has expired and will be blocked today. Update PAN immediately at sbi-kyc-verify.top or call 9876501234.",
  },
  {
    label: "Electricity cut (Hinglish)",
    text: "Aapka bijli connection aaj raat 9:30 baje kaat diya jayega kyunki pichle mahine ka bill update nahi hua. Turant electricity officer ko call karein 9812345670.",
  },
  {
    label: "OTP request (Hindi)",
    text: "आपके खाते में संदिग्ध लेनदेन हुआ है। सुरक्षा के लिए अभी आपको भेजा गया OTP हमें बताएं।",
  },
  {
    label: "Bank alert (genuine)",
    text: "Rs 2,450.00 debited from A/c XX1234 on 28-11-26 to VPA swiggy@icici. Not you? Call 1800-111-109 to report. -SBI",
  },
  {
    label: "Friend asking for money",
    text: "Yaar 200 bhej de UPI pe, canteen me card nahi chal raha. Shaam ko de dunga.",
  },
];

export const heroDemo = examples[0].text;
