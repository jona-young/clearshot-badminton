"use client";

import { MenuIcon } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { buttonVariants } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { nav, site } from "@/content/site";

// The phone menu. Tapping a link closes it; otherwise it would stay open on top of the new page.
export function MobileMenu() {
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <SheetTrigger className={buttonVariants({ variant: "ghost", size: "icon", className: "md:hidden" })}>
        <MenuIcon />
        <span className="sr-only">Open menu</span>
      </SheetTrigger>
      <SheetContent side="right" className="p-6">
        <SheetTitle>{site.name}</SheetTitle>
        <nav className="mt-4 flex flex-col gap-1">
          {[...nav, { href: "/contact", label: "Contact" }].map((item) => (
            <Link
              key={item.href}
              href={item.href}
              onClick={close}
              className={buttonVariants({ variant: "ghost", className: "justify-start" })}
            >
              {item.label}
            </Link>
          ))}
          <Link href="/replay" onClick={close} className={buttonVariants({ className: "mt-2" })}>
            Try the demo
          </Link>
        </nav>
      </SheetContent>
    </Sheet>
  );
}
