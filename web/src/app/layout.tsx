import type { Metadata } from "next";
import { Bricolage_Grotesque, Permanent_Marker, Space_Mono } from "next/font/google";
import "./globals.css";

// Brand fonts (docs/brand/README.txt): Bricolage Grotesque for text and headings,
// Space Mono for numbers and labels, Permanent Marker for short handwritten notes.
const bricolage = Bricolage_Grotesque({
  variable: "--font-bricolage",
  subsets: ["latin"],
});

const spaceMono = Space_Mono({
  variable: "--font-space-mono",
  subsets: ["latin"],
  weight: ["400", "700"],
});

const marker = Permanent_Marker({
  variable: "--font-permanent-marker",
  subsets: ["latin"],
  weight: "400",
});

export const metadata: Metadata = {
  title: "Clearshot",
  description: "Badminton match video to 3D rally replay",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${bricolage.variable} ${spaceMono.variable} ${marker.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
