import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fourth Down Decision Lab",
  description: "Transparent, team-aware NFL fourth-down decision support.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

