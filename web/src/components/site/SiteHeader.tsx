import { MenuIcon } from "lucide-react";
import Link from "next/link";

import { buttonVariants } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { nav, site } from "@/content/site";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b bg-background/80 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4">
        <Link href="/" className="font-semibold tracking-tight">
          {site.name}
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {nav.map((item) => (
            <Link key={item.href} href={item.href} className={buttonVariants({ variant: "ghost" })}>
              {item.label}
            </Link>
          ))}
          <Link href="/replay" className={buttonVariants({ className: "ml-2" })}>
            Try the demo
          </Link>
        </nav>

        <Sheet>
          <SheetTrigger className={buttonVariants({ variant: "ghost", size: "icon", className: "md:hidden" })}>
            <MenuIcon />
            <span className="sr-only">Open menu</span>
          </SheetTrigger>
          <SheetContent side="right" className="p-6">
            <SheetTitle>{site.name}</SheetTitle>
            <nav className="mt-4 flex flex-col gap-1">
              {nav.map((item) => (
                <Link key={item.href} href={item.href} className={buttonVariants({ variant: "ghost", className: "justify-start" })}>
                  {item.label}
                </Link>
              ))}
              <Link href="/contact" className={buttonVariants({ variant: "ghost", className: "justify-start" })}>
                Contact
              </Link>
              <Link href="/replay" className={buttonVariants({ className: "mt-2" })}>
                Try the demo
              </Link>
            </nav>
          </SheetContent>
        </Sheet>
      </div>
    </header>
  );
}
