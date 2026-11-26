"use client";

import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

// No backend yet: the form opens the visitor's own email app with the message filled in.
export function ContactForm({ to }: { to: string }) {
  const [name, setName] = useState("");
  const [topic, setTopic] = useState("");
  const [message, setMessage] = useState("");

  const href = `mailto:${to}?subject=${encodeURIComponent(topic || "Clearshot")}&body=${encodeURIComponent(
    `${message}\n\n${name}`,
  )}`;

  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault();
        window.location.href = href;
      }}
    >
      <div className="flex flex-col gap-2">
        <Label htmlFor="name">Your name</Label>
        <Input id="name" value={name} onChange={(e) => setName(e.target.value)} />
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor="topic">Subject</Label>
        <Input
          id="topic"
          placeholder="e.g. Club plan for 6 courts"
          value={topic}
          onChange={(e) => setTopic(e.target.value)}
        />
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor="message">Message</Label>
        <Textarea id="message" rows={6} required value={message} onChange={(e) => setMessage(e.target.value)} />
      </div>
      <Button type="submit" size="lg" className="w-fit px-4">
        Open in my email app
      </Button>
    </form>
  );
}
