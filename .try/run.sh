bad=0
for job in .try/jobs/*.sh; do
  name=$(basename "$job" .sh); clock=$SECONDS
  echo "@@@ $name"
  bash "$job" 2>&1; code=$?
  echo "@@@ end $name $code $((SECONDS - clock)) s"
  [ $code = 0 ] || bad=1
done
exit $bad
