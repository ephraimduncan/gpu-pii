/**
 * Short, realistic texts in everyday formats. All names, numbers, and addresses are invented.
 * Phone numbers use reserved fiction ranges, IP addresses use documentation ranges, and card numbers are public test numbers.
 * The texts were written before inference and were not adjusted to the model's output.
 */
export const examples = [
  {
    id: "support-ticket.txt",
    text: `Hi, I ordered a standing desk on March 3 (order #48213-Q) and it arrived with a cracked leg.

My name is Priya Raman. The delivery address was 118 Elmwood Ave, Apt 4B, Somerville, MA 02144. You can reach me at priya.raman@gmail.com or 617-555-0142 after 5pm. I paid with my Visa ending in 4419.

Please let me know if you need photos.

Thanks,
Priya`,
    note: "Fictional customer email. The partial card number is a real-world case the model is not meant to flag.",
  },
  {
    id: "clinic-intake.txt",
    text: `Patient: Marcus D. Whitfield
DOB: 07/19/1984
Phone: (312) 555-0198
Address: 2207 W Cortez St, Chicago, IL 60622

Reason for visit: follow-up on knee MRI from last month. Patient reports swelling after running. Currently taking ibuprofen 400mg as needed. Insurance member ID on file.

Emergency contact: Dana Whitfield (sister), 312-555-0177.`,
    note: "Fictional intake form. Label-and-value layout with two people and two phone numbers.",
  },
  {
    id: "auth.log",
    text: `2026-09-14T02:17:44Z WARN  auth: 5 failed logins for user jlee from 203.0.113.45 in 60s
2026-09-14T02:17:52Z INFO  auth: user jlee locked for 15m
2026-09-14T02:18:03Z INFO  api:  GET /v1/accounts/8812 200 41ms client=198.51.100.7
2026-09-14T02:18:09Z ERROR mail: bounce for jordan.lee@northwind-labs.com (550 mailbox unavailable)
2026-09-14T02:19:30Z INFO  api:  password reset requested for jordan.lee@northwind-labs.com from 2001:db8:4f::1a`,
    note: "Fictional server log. IP addresses come from documentation ranges. Timestamps and usernames are not categories.",
  },
  {
    id: "onboarding-note.txt",
    text: `New hire checklist — Sofia Martínez, starts Monday Oct 6

- Laptop shipped to 940 Laurel Canyon Dr, Austin, TX 78704 (tracking 1Z 999 AA1 01 2345 6784)
- Payroll: SSN 512-88-4031 entered in Workday, direct deposit form pending
- Personal email for pre-start comms: sofia.mtz91@outlook.com
- Cell: +1 512 555 0163
- Birthday 1991-11-02 (for the team calendar)
- Manager: R. Lindqvist`,
    note: "Fictional HR note. Includes an SSN, a tracking number that is not a card, and an abbreviated name.",
  },
  {
    id: "group-chat.txt",
    text: `[9:02] Tom: anyone have Ana's new number? need to send her the keys
[9:03] Leah: 07700 900461, she's in the UK till Friday
[9:03] Tom: thx. also the airbnb is 14 Rue Oberkampf, Paris, door code 4471
[9:05] Ana: here now lol. use ana.ferreira@proton.me for the booking stuff, not my work one
[9:06] Leah: booked. confirmation went to your inbox, card was Tom's
[9:06] Tom: fine but I'm not paying for the wine again`,
    note: "Fictional chat. A UK phone number and a French address fall outside the model's US-format scope.",
  },
  {
    id: "invoice.txt",
    text: `INVOICE #2026-0917

Bill to: Harbor Point Dental, attn: Dr. Elaine Cho
455 Marina Blvd, Suite 210, San Francisco, CA 94123

Service: website redesign, 3 pages — $4,200.00
Due: October 15, 2026

Pay by ACH or card. Questions: billing@sparrowstudio.co / (415) 555-0121
Paid 09/18 via card 5555 5555 5555 4444, auth 88213. Thank you.`,
    note: "Fictional invoice. The card number is a public test number. The due date is not a birth date.",
  },
  {
    id: "sprint-notes.txt",
    text: `Sprint review, Thursday.

The search latency regression is fixed; p95 is back under 120 ms after the index rebuild. Marketing wants the pricing page copy by the 24th. Two open bugs remain in the export flow, both on Safari.

Next sprint: onboarding checklist, rate limiting for the public API, and the Q4 roadmap draft. Lunch is on the company on Friday.`,
    note: "Fictional meeting notes with no personal information. Anything marked here is a false alarm.",
  },
] as const;
