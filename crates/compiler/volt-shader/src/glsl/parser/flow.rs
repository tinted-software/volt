use super::*;

impl<'a> Parser<'a> {
    pub(super) fn emit(&mut self, op: Op, pos: Position) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node { op, pos });
        id
    }

    fn slot(&mut self, initial: Operand, pos: Position) -> usize {
        self.emit(Op::Slot(initial), pos)
    }

    /// A mutable binding visible across a branch or back edge needs a stable
    /// register. Bindings outside control regions can remain SSA aliases.
    pub(super) fn pin_bindings(&mut self, pos: Position) {
        for (i, binding) in self.variables.iter_mut().enumerate() {
            if (i >= self.globals && i < self.locals)
                || !matches!(binding.storage, Storage::Variable | Storage::Varying)
                || (binding.storage == Storage::Varying && self.stage == ShaderStage::Fragment)
            {
                continue;
            }
            for (slot, value) in binding
                .slots
                .iter_mut()
                .zip(&mut binding.value.lanes)
                .take(binding.value.width)
            {
                if slot.is_none() {
                    let id = self.nodes.len();
                    self.nodes.push(Node {
                        op: Op::Slot(value.unwrap_or(Operand::ZERO)),
                        pos,
                    });
                    *slot = Some(id);
                    *value = value.map(|_| Operand::Temp(id, false));
                }
            }
        }
    }

    pub(super) fn values(&self) -> Vec<Components> {
        self.variables.iter().map(|binding| binding.value).collect()
    }

    pub(super) fn unpin_since(&mut self, start: usize, values: &[Components]) {
        self.nodes.truncate(start);
        self.restore_values(values);
        for binding in &mut self.variables {
            for slot in &mut binding.slots {
                if slot.is_some_and(|id| id >= start) {
                    *slot = None;
                }
            }
        }
    }

    pub(super) fn restore_values(&mut self, values: &[Components]) {
        for (binding, &value) in self.variables.iter_mut().zip(values) {
            binding.value = value;
        }
    }

    pub(super) fn intersect_values(&mut self, values: &[Components]) {
        for (binding, &previous) in self.variables.iter_mut().zip(values) {
            binding.value.intersect(previous);
        }
    }

    pub(super) fn snapshot(
        &mut self,
        mut value: Components,
        slots: [Option<usize>; 4],
        pos: Position,
    ) -> Components {
        for (lane, slot) in value.lanes.iter_mut().zip(slots) {
            if let (Some(value), Some(_)) = (*lane, slot) {
                *lane = Some(Operand::Temp(self.emit(Op::Load(value), pos), false));
            }
        }
        value
    }

    pub(super) fn begin_flow(&mut self, pos: Position) {
        self.pin_bindings(pos);
        if self.return_state.is_none() {
            let active = self.slot(Operand::float(1.0), pos);
            let value = self.result.map(|ty| {
                let mut components = Components::typed(ty);
                for lane in components.lanes.iter_mut().take(ty.width) {
                    *lane = Some(Operand::Temp(self.slot(Operand::ZERO, pos), false));
                }
                components
            });
            self.return_state = Some(ReturnState { active, value });
        }
        self.flow_depth += 1;
    }

    pub(super) fn condition(&mut self) -> Result<Operand, Diagnostic> {
        let expr = self.expression(1, 0)?;
        Self::boolean_operand(expr)
    }

    pub(super) fn boolean_operand(expr: Expr) -> Result<Operand, Diagnostic> {
        let value = expr.value.components();
        if !value.boolean {
            return Err(Diagnostic::at(expr.pos, "condition requires a scalar bool"));
        }
        value.read(0, expr.pos)
    }

    pub(super) fn statements(&mut self, depth: usize, scope: usize) -> Result<(), Diagnostic> {
        let mut guards = 0;
        while !self.token.is("}") {
            if self.returned {
                self.skip_to_block_end()?;
                break;
            }
            let returns = self.returns;
            self.statement(depth, scope)?;
            if self.returns != returns && !self.returned && !self.token.is("}") {
                let Some(state) = self.return_state else {
                    unreachable!("conditional return has an active slot");
                };
                self.emit(
                    Op::If(Operand::Temp(state.active, false), false),
                    self.token.pos,
                );
                self.flow_depth += 1;
                guards += 1;
            }
        }
        for _ in 0..guards {
            self.emit(Op::EndIf, self.token.pos);
        }
        self.flow_depth -= guards;
        Ok(())
    }

    fn scoped_statement(&mut self, depth: usize) -> Result<(), Diagnostic> {
        let scope = self.variables.len();
        self.statement(depth + 1, scope)?;
        self.variables.truncate(scope);
        Ok(())
    }

    pub(super) fn if_statement(&mut self, depth: usize) -> Result<(), Diagnostic> {
        let pos = self.next()?.pos;
        self.expect("(")?;
        let condition = self.condition()?;
        self.expect(")")?;
        self.begin_flow(pos);
        let incoming = self.values();
        self.emit(Op::If(condition, false), pos);
        self.scoped_statement(depth)?;
        let then_returns = core::mem::take(&mut self.returned);
        if self.eat("else")? {
            let then_values = self.values();
            self.restore_values(&incoming);
            self.emit(Op::Else, pos);
            self.scoped_statement(depth)?;
            if self.returned {
                self.restore_values(&then_values);
            } else if !then_returns {
                self.intersect_values(&then_values);
            }
            self.returned &= then_returns;
        } else if then_returns {
            self.restore_values(&incoming);
        } else {
            self.intersect_values(&incoming);
        }
        self.emit(Op::EndIf, pos);
        self.flow_depth -= 1;
        Ok(())
    }

    fn save(&self) -> Body<'a> {
        Body {
            first: self.token,
            rest: self.lex.state(),
        }
    }

    fn resume(&mut self, body: Body<'a>) {
        self.token = body.first;
        self.lex.resume(body.rest);
    }

    pub(super) fn loop_jump(&mut self) -> Result<(), Diagnostic> {
        let token = self.next()?;
        if self.loops.is_empty() {
            return Err(token.error("break and continue require an enclosing loop"));
        }
        self.expect(";")?;
        let is_break = token.is("break");
        let mut op = if is_break { Op::Break } else { Op::Continue };
        if let Some(Some(target)) = self.loops.last_mut() {
            let exit = target.exit;
            // Continue can bypass writes needed by the tail. A do-while break
            // bypasses the test entirely but can affect reads after the loop.
            if !is_break || target.bottom_test {
                let paths = if is_break {
                    &mut target.breaks
                } else {
                    &mut target.continues
                };
                if let Some(values) = paths {
                    for (before, binding) in values.iter_mut().zip(&self.variables) {
                        before.intersect(binding.value);
                    }
                } else {
                    *paths = Some(self.variables.iter().map(|binding| binding.value).collect());
                }
            }
            if is_break {
                self.emit(Op::Store(exit, Operand::float(1.0)), token.pos);
            }
            op = Op::Break;
        }
        self.emit(op, token.pos);
        Ok(())
    }

    fn break_unless(&mut self, condition: Operand, pos: Position) {
        self.emit(Op::If(condition, true), pos);
        self.emit(Op::Break, pos);
        self.emit(Op::EndIf, pos);
    }

    pub(super) fn loop_statement(&mut self, depth: usize) -> Result<(), Diagnostic> {
        let keyword = self.next()?;
        let pos = keyword.pos;
        if keyword.is("do") {
            return self.do_loop(depth, pos);
        }
        let for_loop = keyword.is("for");
        let scope = self.variables.len();
        self.expect("(")?;
        if for_loop && !self.eat(";")? {
            if ty(self.token).is_some() || self.token.is("const") {
                self.declaration(Some(scope))?;
            } else {
                self.assignment()?;
                self.expect(";")?;
            }
        }
        self.begin_flow(pos);
        let start = self.emit(Op::Loop, pos);
        if !for_loop || !self.token.is(";") {
            let test = self.condition()?;
            self.break_unless(test, pos);
        }
        let incoming = self.values();
        if for_loop {
            self.expect(";")?;
        }
        if self.eat(")")? {
            self.loops.push(None);
            let returns = self.returns;
            self.scoped_statement(depth)?;
            self.loops.pop();
            self.break_on_return(returns, pos);
        } else if for_loop {
            // The update is in the header syntactically but reads the values
            // reaching the end of the body (including from continue paths).
            let update = self.save();
            self.skip_for_update()?;
            self.tail_loop_body(depth, pos, false)?;
            let end = self.save();
            self.resume(update);
            self.assignment()?;
            self.expect(")")?;
            self.resume(end);
        } else {
            return Err(self.token.error("expected `)`"));
        }
        self.emit(Op::While(start), pos);
        self.flow_depth -= 1;
        self.returned = false;
        self.restore_values(&incoming);
        self.variables.truncate(scope);
        Ok(())
    }

    fn skip_for_update(&mut self) -> Result<(), Diagnostic> {
        let mut parens = 0;
        loop {
            match self.next()?.kind {
                Kind::Punct("(") => parens += 1,
                Kind::Punct(")") if parens == 0 => return Ok(()),
                Kind::Punct(")") => parens -= 1,
                Kind::End | Kind::Punct("{" | "}" | ";") => {
                    return Err(self.token.error("expected `)` after for update"));
                }
                _ => (),
            }
        }
    }

    fn do_loop(&mut self, depth: usize, pos: Position) -> Result<(), Diagnostic> {
        self.begin_flow(pos);
        let start = self.emit(Op::Loop, pos);
        let breaks = self.tail_loop_body(depth, pos, true)?;
        self.expect("while")?;
        self.expect("(")?;
        let condition = self.condition()?;
        self.expect(")")?;
        self.expect(";")?;
        self.break_unless(condition, pos);
        self.emit(Op::While(start), pos);
        self.flow_depth -= 1;
        if let Some(breaks) = breaks {
            self.intersect_values(&breaks);
            self.returned = false;
        }
        Ok(())
    }

    fn tail_loop_body(
        &mut self,
        depth: usize,
        pos: Position,
        bottom_test: bool,
    ) -> Result<Option<Vec<Components>>, Diagnostic> {
        // An inner single-iteration loop joins divergent lanes at the tail.
        // Both jumps exit the inner loop, but only break skips the tail.
        let exit = self.slot(Operand::ZERO, pos);
        let body = self.emit(Op::Loop, pos);
        self.loops.push(Some(TailLoop {
            exit,
            bottom_test,
            breaks: None,
            continues: None,
        }));
        let returns = self.returns;
        self.scoped_statement(depth)?;
        let Some(Some(target)) = self.loops.pop() else {
            unreachable!("tail loop has an inner scope");
        };
        if let Some(continues) = &target.continues {
            if self.returned {
                self.restore_values(continues);
                self.returned = false;
            } else {
                self.intersect_values(continues);
            }
        }
        self.emit(Op::Break, pos);
        self.emit(Op::While(body), pos);
        self.emit(Op::If(Operand::Temp(exit, false), false), pos);
        self.emit(Op::Break, pos);
        self.emit(Op::EndIf, pos);
        self.break_on_return(returns, pos);
        Ok(target.breaks)
    }

    fn break_on_return(&mut self, returns: usize, pos: Position) {
        if self.returns != returns {
            let Some(state) = self.return_state else {
                unreachable!("conditional return has an active slot");
            };
            self.break_unless(Operand::Temp(state.active, false), pos);
        }
    }
}
