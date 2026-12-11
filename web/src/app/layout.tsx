import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "UPI Dispute Triage Engine",
  description:
    "Interactive triage ticket extractor and streaming customer response workbench.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
